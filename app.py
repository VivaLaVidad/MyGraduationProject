from flask import Flask, request, jsonify, g
from flask_cors import CORS
import pymysql
import pandas as pd
from geopy.distance import geodesic
import requests
import random
import math
import json
import re
import time
import hashlib
import threading
import functools
import numpy as np
from functools import lru_cache
from datetime import datetime, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from openai import OpenAI
import traceback
import concurrent.futures
import warnings

# 屏蔽 pandas SQLAlchemy DBAPI2 UserWarning（不影响功能，只是噪音）
warnings.filterwarnings("ignore", message=".*SQLAlchemy connectable.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")

# ── 可选依赖（毕业设计评分增强）────────────────────────────
try:
    import jwt as pyjwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False
    print("⚠️ PyJWT未安装，用户认证将使用简化模式。运行: pip install PyJWT")

try:
    import bcrypt
    BCRYPT_AVAILABLE = True
except ImportError:
    BCRYPT_AVAILABLE = False
    print("⚠️ bcrypt未安装，密码将使用SHA256。运行: pip install bcrypt")

app = Flask(__name__)
CORS(app)

# ==========================================
# ⚙️ 全局配置区域
# ==========================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'db': 'travel_ai_db',
    'charset': 'utf8mb4'
}

AMAP_WEB_KEY  = 'ca456ea7cb246a8982815e5803686f98'
LLM_API_KEY   = "ollama"
LLM_BASE_URL  = "http://localhost:11434/v1"
LLM_MODEL     = "qwen3:8b"
JWT_SECRET    = "qwen3_travel_ai_secret_2024"
JWT_EXPIRE_H  = 24

OSM_OVERPASS_URL  = "https://overpass-api.de/api/interpreter"
WIKIPEDIA_API_URL = "https://zh.wikipedia.org/w/api.php"
AMAP_WEATHER_URL  = "https://restapi.amap.com/v3/weather/weatherInfo"

def get_db_connection():
    return pymysql.connect(**DB_CONFIG)

# ── 轻量级 MySQL 连接池（避免每次请求重新建连，减少延迟 50~200ms）──────────────
class _SimpleDBPool:
    """简单的线程安全MySQL连接池（不依赖第三方库）"""
    def __init__(self, config: dict, pool_size: int = 8):
        self._config    = config
        self._pool_size = pool_size
        self._pool: list =[]
        self._lock      = threading.Lock()
        # 预热：启动时建立 min_conns 个连接
        for _ in range(min(3, pool_size)):
            try:
                self._pool.append(pymysql.connect(**config))
            except Exception:
                pass

    def get(self):
        with self._lock:
            # 优先复用健康连接
            while self._pool:
                conn = self._pool.pop()
                try:
                    conn.ping(reconnect=True)
                    return conn
                except Exception:
                    pass
        # 池为空时新建连接
        return pymysql.connect(**self._config)

    def release(self, conn):
        if conn is None:
            return
        try:
            conn.rollback()
            with self._lock:
                if len(self._pool) < self._pool_size:
                    self._pool.append(conn)
                    return
            conn.close()
        except Exception:
            try: conn.close()
            except Exception: pass

_db_pool = None  # 在 app 初始化后赋值

def get_pooled_db():
    """从连接池获取连接，优先使用池化连接"""
    if _db_pool is not None:
        return _db_pool.get()
    return pymysql.connect(**DB_CONFIG)

def release_db(conn):
    """归还连接到池"""
    if _db_pool is not None:
        _db_pool.release(conn)
    else:
        try: conn.close()
        except Exception: pass

# ==========================================
# 🗄️ 内存缓存层（多维度缓存）
# ==========================================
_route_cache      = {}
_weather_cache    = {}
_cf_matrix_cache  = {}
_hot_spots_cache  = {}

CACHE_TTL        = 300
WEATHER_TTL      = 600
CF_MATRIX_TTL    = 1800
HOT_SPOTS_TTL    = 300
_cache_lock      = threading.Lock()
_cf_lock         = threading.Lock()

def _route_cache_key(city, tags, days, must_visit, budget_pref):
    raw = f"{city}|{tags}|{days}|{must_visit}|{budget_pref}"
    return hashlib.md5(raw.encode()).hexdigest()

def get_cached_route(key):
    with _cache_lock:
        if key in _route_cache:
            result, ts = _route_cache[key]
            if time.time() - ts < CACHE_TTL:
                return result
            del _route_cache[key]
    return None

def set_cached_route(key, result):
    with _cache_lock:
        _route_cache[key] = (result, time.time())

# ==========================================
# 🔐 用户认证系统（JWT + bcrypt）
# ==========================================

def hash_password(password: str) -> str:
    if BCRYPT_AVAILABLE:
        return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password: str, hashed: str) -> bool:
    if BCRYPT_AVAILABLE:
        try:
            return bcrypt.checkpw(password.encode(), hashed.encode())
        except Exception:
            pass
    return hashlib.sha256(password.encode()).hexdigest() == hashed

def generate_token(user_id: int, username: str) -> str:
    payload = {
        "user_id":  user_id,
        "username": username,
        "exp":      datetime.utcnow() + timedelta(hours=JWT_EXPIRE_H),
        "iat":      datetime.utcnow(),
    }
    if JWT_AVAILABLE:
        return pyjwt.encode(payload, JWT_SECRET, algorithm="HS256")
    import base64
    return base64.b64encode(json.dumps(payload).encode()).decode()

def decode_token(token: str) -> dict | None:
    if JWT_AVAILABLE:
        try:
            return pyjwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        except Exception:
            return None
    try:
        import base64
        return json.loads(base64.b64decode(token.encode()).decode())
    except Exception:
        return None

def jwt_required(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        token = auth_header.replace("Bearer ", "").strip()
        if not token:
            return jsonify({"code": 401, "msg": "未登录，请先获取Token"})
        payload = decode_token(token)
        if not payload:
            return jsonify({"code": 401, "msg": "Token无效或已过期"})
        g.user_id  = payload.get("user_id")
        g.username = payload.get("username")
        return f(*args, **kwargs)
    return wrapper

def optional_jwt(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        token = auth_header.replace("Bearer ", "").strip()
        g.user_id  = None
        g.username = None
        if token:
            payload = decode_token(token)
            if payload:
                g.user_id  = payload.get("user_id")
                g.username = payload.get("username")
        return f(*args, **kwargs)
    return wrapper

# ==========================================
# 🤖 AI 核心服务
# ==========================================
# ── Qwen3 系统提示词（按任务分级）────────────────────────────
# 🔑 JSON解析专用：极致精简，禁止一切多余输出
QWEN3_JSON_SYSTEM = (
    "你是一个专门用于提取结构化数据的AI助手。请严格按照要求的格式输出，不要输出任何额外的解释、思考过程或Markdown代码块标记。"
)

# 🔑 旅游文案专用：充分发挥Qwen3 8B的写作能力
QWEN3_TRAVEL_SYSTEM = (
    "你是中国顶级旅游博主兼金牌地接导游，精通全国各地人文历史、美食文化、出行攻略。"
    "用充满感情、亲切幽默的口吻写作，像给好朋友发旅行笔记一样自然真实。"
    "禁止输出任何客套开场白，直接进入正文。每个段落用换行分隔，善用Emoji增加视觉层次感。"
)

# 🔑 景点解说专用：单点深度介绍
QWEN3_SPOT_SYSTEM = (
    "你是专业金牌导游，对每个景点都有深度了解。用生动、幽默、引人入胜的语言介绍景点，"
    "提供核心亮点、历史背景和独家游览建议。语气自然，多用具体细节而非空洞形容词。"
)

# ── Qwen3 性能调优常量 ────────────────────────────────────────────

# 意图解析：只需JSON，输出极短
LLM_INTENT_TIMEOUT    = 40
LLM_INTENT_MAX_TOKENS = 300   # 略增，防止复杂query被截断

# ⚡ 旅游寄语：核心修复！
# 问题根因：中文约1.5~2 token/字，450 token仅够225字，远不足完整寄语
# num_predict 是Ollama底层硬截断，与max_tokens双重叠加导致严重截断
LLM_GUIDE_TIMEOUT     = 150   # 本地8B模型生成800字约需60~100s，给足余量
LLM_GUIDE_MAX_TOKENS  = 1500  # 800字中文 × 1.5 token/字 = 1200 token，不再截断

# 景点AI解说：短文本，快速响应
LLM_SPOT_TIMEOUT      = 30   # 单点解说一般几秒内完成，超30s视为异常
LLM_SPOT_MAX_TOKENS   = 320  # 200~300字左右足够，无需过高上限

# 旅游寄语硬超时（用于整体接口保护，防止LLM异常卡死）
LLM_GUIDE_HARD_TIMEOUT = 90

# ── Ollama 硬件级参数（最重要的性能杠杆）────────────────────────────────────
# 说明：这些参数通过 extra_body.options 直接传给 Ollama，绕过 OpenAI API 兼容层
# 直接控制 llama.cpp 底层执行，是最有效的加速手段

# 上下文窗口：意图解析用小窗口（快），文案生成用大窗口（质量）
LLM_INTENT_NUM_CTX    = 1024  
LLM_GUIDE_NUM_CTX     = 4096  
LLM_INTENT_NUM_THREAD = 0     # 0=auto，ollama自动选最优线程数（通常=物理核心数）

# GPU显存优化（如有NVIDIA GPU）
# num_gpu=-1 表示尽量将所有层放GPU，0=纯CPU，具体层数根据显存自动决定
LLM_NUM_GPU = -1  # 若无GPU可改为0，纯CPU推理

def _ollama_extra(max_tokens: int, temperature: float = None,
                  num_ctx: int = None, task: str = "guide") -> dict:
    """
    构造 Ollama extra_body，包含硬件级优化参数。
    task='intent' 使用最小ctx加速解析；task='guide' 使用标准ctx保证质量。
    """
    opts: dict = {
        "num_predict": max_tokens,  # 硬截断，防止输出超长
        # ── 硬件优化 ──
        "num_gpu":    LLM_NUM_GPU,  # GPU层数，-1=全放GPU（最快）
        "num_thread": LLM_INTENT_NUM_THREAD,  # 0=自动CPU线程
        "f16_kv":     True,         # 半精度KV缓存，比FP32快且省显存
        "low_vram":   False,        # 显存充足时关闭，True会牺牲速度
        "mmap":       True,         # 内存映射加载，减少I/O等待
        "use_mlock":  False,        # 不锁内存（锁内存会拖慢其他进程）
        # ── 生成质量 ──
        "repeat_penalty": 1.1,      # 轻微重复惩罚，防止输出循环
    }
    # ── 上下文窗口与温度：按任务类型做更细粒度控制，以提升速度 ──
    if task == "intent":
        # 意图解析：不需要长上下文和创造性，压缩窗口 + 降低温度提速
        opts["num_ctx"] = 512 if num_ctx is None else num_ctx
        if temperature is None:
            opts["temperature"] = 0.4
    elif task == "spot":
        # 景点解说：中等上下文即可，兼顾细节与性能
        opts["num_ctx"] = 1024 if num_ctx is None else num_ctx
        if temperature is not None:
            opts["temperature"] = temperature
    else:
        # 行程长文：保持大上下文保证写作质量
        opts["num_ctx"] = (LLM_GUIDE_NUM_CTX if num_ctx is None else num_ctx)
        if temperature is not None:
            opts["temperature"] = temperature

    # 显式 keep_alive，防止模型频繁从磁盘重新加载
    return {"options": opts, "keep_alive": "30m"}  # keep_alive防止模型被卸载出VRAM

def _clean_llm_output(text: str) -> str:
    """清洗LLM输出：移除think标签、代码块标记，保留换行结构"""
    text = re.sub(r'<think>[\s\S]*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'```(?:json)?', '', text)
    text = text.replace('```', '')
    # 规范化连续空行（最多保留一个空行）
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def _check_finish_reason(response) -> bool:
    """检查是否因token限制被截断，True表示正常完成"""
    try:
        reason = response.choices[0].finish_reason
        if reason == 'length':
            print("⚠️ 警告：输出因token限制被截断，请增大 max_tokens！")
            return False
        return True
    except Exception:
        return True

def _calc_budget_pref(bt: int, ppl: int, dys: int) -> str:
    if bt <= 0:
        return 'normal'
    per = bt / max(ppl, 1) / max(dys, 1)
    if per <= 60:        
        return 'ultra_low'
    elif per <= 200:     
        return 'low'
    elif per <= 600:     
        return 'normal'
    else:                
        return 'high'



def is_foreign_city(city: str) -> bool:
    """检查城市是否为海外城市"""
    if not city:
        return False
    
    # 中国主要城市列表
    china_cities = {
        '北京','上海','广州','深圳','成都','西安','杭州','南京','武汉','重庆',
        '厦门','苏州','丽江','大理','桂林','三亚','青岛','哈尔滨','拉萨','敦煌',
        '张家界','黄山','天津','昆明','贵阳','洛阳','扬州','无锡','大连','沈阳','珠海',
        '乌鲁木齐','喀什','吐鲁番','伊宁','阿勒泰','喀纳斯','库车','和田','克拉玛依',
        '日喀则','林芝','西宁','张掖','嘉峪关','九寨沟','稻城',
        '济南','淄博','烟台','威海','临沂','菏泽','泰安','曲阜','潍坊','临淄',
        '眉山','江油','绵阳','泸州','宜宾','自贡','攀枝花','德阳',
        '南昌','赣州','景德镇','婺源','庐山','九江',
        '长春','吉林','延吉','牡丹江','佳木斯',
        '呼伦贝尔','通辽','赤峰','鄂尔多斯',
        '汤阴','商丘','开封','郑州','安阳','新乡',
        '滁州','合肥','黄山','宣城','芜湖','池州',
        '温州','宁波','绍兴','舟山','台州','嘉兴','金华',
        '福州','泉州','莆田','漳州',
        '柳州','梧州','北海','防城港',
        '遵义','铜仁','凯里','荔波',
        '丽水','文山','保山','普洱','玉溪','临沧',
        '嘉峪关','武威','天水','平凉','庆阳',
        '乐山','雅安','康定','甘孜','阿坝',
        '奉化','韶山','淮安','广安','中山','仪陇','安庆','乐亭','乐安','湘潭',
        '灵寿','梅州','会同','永顺','衡阳','新县','祁阳','苏州','交城','扬州',
        '天津','富平','辽阳','张家界','太原','吉林','烟台','北京','郑州','长沙',
        '杭州','安庆','浙江','黄冈','金华','绍兴'
    }
    
    # 检查城市是否在中国城市列表中
    return city not in china_cities


class LLM_Service:
    def __init__(self):
        self.client = None
        # ── 意图解析结果缓存（相同query直接复用，无需再调LLM）────────────────
        self._intent_cache: dict = {}   # key=文本hash → (结果, 时间戳)
        self._intent_cache_ttl  = 3600  # 1小时内相同query直接复用
        self._intent_cache_lock = threading.Lock()
        try:
            self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
            print(f"✅ 本地 {LLM_MODEL} 模型初始化成功！")
            # ── 异步预热：启动时向模型发一个极短请求，把模型加载进显存/内存 ──
            threading.Thread(target=self._warmup, daemon=True).start()
        except Exception as e:
            print(f"⚠️ 模型初始化失败: {e}")

    def _warmup(self):
        """启动时预热Qwen3，避免第一次请求时等待模型加载（冷启动可能需要10~30s）"""
        try:
            print("🔥 Qwen3 预热中（异步，不阻塞启动）...")
            t0 = time.time()
            self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": QWEN3_JSON_SYSTEM},
                    {"role": "user",   "content": '{"city":"北京","days":1}'}
                ],
                max_tokens=10,
                timeout=60,
                extra_body=_ollama_extra(10, task="intent"),
            )
            print(f"🔥 Qwen3 预热完成（{time.time()-t0:.1f}s），后续响应将更快！")
        except Exception as e:
            print(f"⚠️ 预热跳过: {e}")

    def _get_intent_cache(self, text: str):
        key = hashlib.md5(text.encode()).hexdigest()
        with self._intent_cache_lock:
            if key in self._intent_cache:
                result, ts = self._intent_cache[key]
                if time.time() - ts < self._intent_cache_ttl:
                    return result
                del self._intent_cache[key]
        return None

    def _set_intent_cache(self, text: str, result: dict):
        key = hashlib.md5(text.encode()).hexdigest()
        with self._intent_cache_lock:
            # 超过200条时清理最旧的50条
            if len(self._intent_cache) > 200:
                oldest = sorted(self._intent_cache.items(), key=lambda x: x[1][1])[:50]
                for k, _ in oldest:
                    del self._intent_cache[k]
            self._intent_cache[key] = (result, time.time())

    def generate_trip_analysis(self, city, days, tags, daily_routes, weather):
        if not self.client:
            return self.fallback(city)
        season_hint = self._get_season_hint(city)

        # ── 构建详细行程上下文 ────────────────────────────────────────
        route_lines =[]
        total_ticket = 0
        free_count   = 0
        paid_count   = 0
        all_spot_names =[]
        if isinstance(daily_routes, dict):
            for day, day_spots in daily_routes.items():
                spots_in_day =[s for s in day_spots if s.get('type') == 'spot']
                names = [s['name'] for s in spots_in_day]
                all_spot_names.extend(names)
                prices =[f"¥{s.get('price',0)}" if s.get('price',0) > 0 else "免费"
                          for s in spots_in_day]
                detail = "、".join(
                    f"{n}({p})" for n, p in zip(names, prices)
                )
                route_lines.append(f"第{day}天：{detail}")
                for s in spots_in_day:
                    p = s.get('price', 0)
                    total_ticket += p
                    if p == 0: free_count += 1
                    else: paid_count += 1
        else:
            route_lines = ["、".join(daily_routes[:8]) if daily_routes else "当地著名景点"]

        route_context = "\n".join(route_lines)

        # ── 提取预算信息 ──────────────────────────────────────────────
        budget_mode = ""
        if "ultra_low" in tags or "当前预算模式: ultra_low" in tags:
            budget_mode = "极限穷游（人均每天不足60元）"
        elif "low" in tags or "当前预算模式: low" in tags:
            budget_mode = "精打细算穷游模式"
        elif "high" in tags or "当前预算模式: high" in tags:
            budget_mode = "不差钱奢华享受"
        else:
            budget_mode = "舒适中等预算"

        # ── 构造高质量 prompt ─────────────────────────────────────────
        prompt = (
            f"我正在规划一次 {city} {days}天 的旅行，偏好：{tags}，预算模式：{budget_mode}。\n\n"
            f"【完整行程安排】\n{route_context}\n\n"
            f"【行程统计】共{len(all_spot_names)}个景点，"
            f"其中免费{free_count}个、付费{paid_count}个，总门票约¥{total_ticket}。\n"
            f"【当前天气/季节】{weather}。{season_hint}\n\n"
            f"请以金牌导游身份，写一篇完整的【{city}{days}日专属旅行笔记】，"
            f"包含以下四个部分，每部分单独一段：\n\n"
            f"🌟 【行程亮点】：用2~3句话精辟点评这条路线的核心魅力，"
            f"抓住{city}最独特的气质写，要有画面感。"
            f"若预算模式为穷游/极限穷游，必须用幽默口吻调侃（如'大学生的钱包决定了你的出行方式，"
            f"但聪明的穷游也能玩得漂亮！'），同时指出如何以低成本获得最大体验。\n\n"
            f"🍜 【必吃美食】：根据行程地点，推荐3~4道{city}最地道的美食，"
            f"写明具体菜品名称、最好吃的街区或市场，"
            f"穷游推荐人均20~50元的苍蝇馆子，奢华推荐特色餐厅大菜，"
            f"语气像当地老饕分享私藏美食一样热情。\n\n"
            f"💡 【避坑攻略】：结合天气（{weather}）、季节（{season_hint}）"
            f"和具体行程景点，给出3条最实用的避坑提醒，"
            f"必须具体（如'xx景点周一闭馆，周末人超多建议早7点前到'），"
            f"拒绝废话和套话。\n\n"
            f"🎒 【出发加油语】：用充满能量的1~2句话收尾，"
            f"让读者迫不及待想出发，带上对{city}的期待感，可以引用相关诗词或名言点睛。\n\n"
            f"要求：总字数600~800字，语气亲切自然如朋友聊天，"
            f"多用具体细节而非空洞形容词，每段之间空一行，善用Emoji。"
        )

        # ── 根据行程天数动态收缩生成长度与超时时间，缩短短行程的等待时间 ──────
        days_safe   = max(1, int(days) if isinstance(days, (int, float)) else 3)
        scale       = min(max(days_safe / 3.0, 0.5), 1.0)  # 0.5x ~ 1.0x
        max_tokens  = int(LLM_GUIDE_MAX_TOKENS * scale)
        guide_to    = int(LLM_GUIDE_TIMEOUT * scale)

        try:
            print(f"🧠 Qwen3 生成旅游指南 "
                  f"(timeout={guide_to}s / max_tokens={max_tokens})...")
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": QWEN3_TRAVEL_SYSTEM},
                    {"role": "user",   "content": prompt}
                ],
                temperature=0.75,
                max_tokens=max_tokens,
                timeout=guide_to,
                extra_body=_ollama_extra(max_tokens, temperature=0.75, task="guide"),
            )
            _check_finish_reason(response)
            res = _clean_llm_output(response.choices[0].message.content)
            print(f"✅ 旅游指南生成完毕（{len(res)}字）")
            return res if res else self.fallback(city)
        except Exception as e:
            print(f"⚠️ 寄语生成失败: {e}")
            return self.fallback(city)

    def generate_spot_description(self, spot_name: str, city: str, tags: str = "") -> str:
        """为单个景点生成AI解说（在景点换一换后调用）"""
        if not self.client:
            return ""
        prompt = (
            f"请深度解说{city}的景点「{spot_name}」"
            f"{'（用户偏好标签：' + tags + '）' if tags else ''}。\n"
            f"作为专业金牌导游，请用引人入胜的语言提供以下信息：\n"
            f"1. 🌟 核心亮点与必看理由（一句话概括其最迷人之处）\n"
            f"2. 📜 历史文化背景或动人传说（增加游览深度）\n"
            f"3. 💡 独家游览建议（如最佳拍照机位、避开人流的时段、隐藏玩法）\n"
            f"总字数控制在200-300字左右，分段输出，语言生动幽默，拒绝枯燥的百科式介绍。"
        )
        try:
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": QWEN3_SPOT_SYSTEM},
                    {"role": "user",   "content": prompt}
                ],
                temperature=0.7,
                max_tokens=LLM_SPOT_MAX_TOKENS,
                timeout=LLM_SPOT_TIMEOUT,
                # 景点解说使用 task="spot"：中等上下文窗口，兼顾细节和性能
                extra_body=_ollama_extra(LLM_SPOT_MAX_TOKENS, temperature=0.7, task="spot"),
            )
            res = _clean_llm_output(response.choices[0].message.content)
            return res
        except Exception as e:
            print(f"⚠️ 景点解说生成失败[{spot_name}]: {e}")
            return ""

    def generate_daily_highlight(self, city: str, day: int, spot_names: list) -> str:
        """为单天行程生成一句亮点slogan"""
        if not self.client or not spot_names:
            return ""
        names_str = "、".join(spot_names[:5])
        prompt = (
            f"请为{city}第{day}天的行程写一句极具吸引力的旅行文案（Slogan）。\n"
            f"今日游览景点：{names_str}。\n"
            f"要求：\n"
            f"1. 结合景点特色和城市气质，富有诗意或趣味性。\n"
            f"2. 字数在15-25字之间。\n"
            f"3. 直接输出这句文案，不要加引号，不要任何多余的解释或前缀。"
        )
        try:
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": QWEN3_JSON_SYSTEM},
                    {"role": "user",   "content": prompt}
                ],
                temperature=0.8,
                max_tokens=100,
                timeout=20,
                # slogan 极短文案，使用小上下文窗口进一步提速
                extra_body=_ollama_extra(100, task="intent", num_ctx=512),
            )
            res = _clean_llm_output(response.choices[0].message.content)
            # 去掉可能的引号
            res = res.strip('"\'""''')
            return res if len(res) <= 30 else res[:30]
        except Exception:
            return ""


    def _get_season_hint(self, city) -> str:
        hot_cities  =['三亚','海口','广州','深圳','厦门','南宁']
        cold_cities =['哈尔滨','长春','沈阳','呼和浩特','阿勒泰']
        high_alt    =['拉萨','西宁','敦煌','丽江','日喀则','林芝','稻城','喀纳斯']
        xinjiang    =['乌鲁木齐','喀什','吐鲁番','伊宁','阿勒泰','库车']
        if any(c in city for c in hot_cities):
            return "城市气候炎热，注意防暑降温。"
        if any(c in city for c in cold_cities):
            return "注意保暖，天气较寒冷。"
        if any(c in city for c in high_alt):
            return "注意高原反应，初到请多休息，备足高原药品。"
        if any(c in city for c in xinjiang):
            return "新疆昼夜温差大，注意多带衣物，防晒必备。"
        return ""

    def parse_user_intent(self, text: str):
        if not self.client:
            return self._rule_based_parse(text)

        # ── 超短输入优先走规则解析：例如“去西安三天穷游”，可直接用规则推断 ────────
        if len(text.strip()) <= 15:
            rule_res = self._rule_based_parse(text)
            if rule_res:
                print(f"⚡ 超短输入优先使用规则解析: {text[:30]}...")
                return rule_res

        # ── 意图缓存命中：相同query直接复用，0延迟 ─────────────────────────
        cached = self._get_intent_cache(text)
        if cached:
            print(f"⚡ 意图缓存命中，0ms直接返回: {text[:30]}...")
            return cached

        # 如果包含故乡/故里关键词但规则解析失败，先尝试快速LLM查询
        if ("故乡" in text or "故里" in text or "出生地" in text or "籍贯" in text or "的故" in text):
            quick_rule = self._rule_based_parse(text)
            if not quick_rule.get("city"):
                person_match = re.search(r"([一-龥]{2,4})(?:的)?(?:故乡|故里|出生地|籍贯)", text)
                if person_match:
                    person_name = person_match.group(1)
                    llm_city = self.query_knowledge_base(f"{person_name}的故乡在哪里", timeout=8)
                    if llm_city and llm_city != "未知":
                        quick_rule["city"] = llm_city
                        print(f"✅ 快速LLM识别: [{person_name}] → [{llm_city}]")
                        self._set_intent_cache(text, quick_rule)
                        return quick_rule


        # ── 优化版 Prompt：紧凑结构，覆盖更多别称，减少输入token ──────────
        prompt = (
            f'从以下句子提取旅行信息，只输出JSON，不要任何说明：\n"{text}"\n\n'
            '返回格式必须是严格的JSON：\n'
            '{"city":"城市名","days":整数,"people":整数,"budget_total":数字或0,"tags":"标签","must_visit":""}\n\n'
            '规则：\n'
            '1. city必须是具体城市，识别文化地理别称：\n'
            '   烧烤/齐国→淄博 | 蒲松龄/聊斋志异/鬼狐→淄博 | 淄博烧烤→淄博\n'
            '   辛弃疾/稼轩→济南 | 孔子/孔孟→曲阜 | 苏轼/三苏→眉山\n'
            '   李白/诗仙→江油 | 杜甫/草堂/天府→成都 | 人间天堂→杭州\n'
            '   山水甲天下→桂林 | 西游记/唐僧→西安 | 诸葛亮/隆中→襄阳\n'
            '   曹操/赤壁→赤壁 | 关羽/解州→运城 | 王羲之/兰亭→绍兴\n'
            '   鲁迅故里→绍兴 | 梁山好汉/水浒→梁山 | 屈原/秭归→宜昌\n'
            '   岳飞→汤阴 | 花木兰→商丘 | 洞庭湖→岳阳 | 黄鹤楼→武汉\n'
            '   省份→省会：新疆→乌鲁木齐,西藏→拉萨,云南→昆明,贵州→贵阳\n'
            '   海外城市保留原名（纽约/东京/巴黎/伦敦等）\n'
            '2. days：中文数字→整数（七→7,三→3,两→2,十→10）\n'
            '3. people：父母/一家三口→3，情侣/朋友→2，独自/一个人→1\n'
            '4. budget_total：未提→0；不限/充足/奢华/不差钱→0且tags加"rich"\n'
            '5. tags只能是：风景/美食/网红/历史/自然/rich 的组合'
        )
        try:
            t0 = time.time()
            print(f"🧠 Qwen3 解析意图（timeout={LLM_INTENT_TIMEOUT}s）: {text[:40]}...")
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": QWEN3_JSON_SYSTEM},
                    {"role": "user",   "content": prompt}
                ],
                temperature=0.0,
                max_tokens=LLM_INTENT_MAX_TOKENS,
                timeout=LLM_INTENT_TIMEOUT,
                extra_body=_ollama_extra(LLM_INTENT_MAX_TOKENS, task="intent"),
            )
            elapsed = time.time() - t0
            raw     = response.choices[0].message.content.strip()
            cleaned = _clean_llm_output(raw)
            match   = re.search(r'\{[\s\S]*\}', cleaned)
            if not match:
                print(f"⚠️ LLM返回无JSON({elapsed:.1f}s)，降级规则解析")
                return self._rule_based_parse(text)
            parsed = json.loads(match.group(0))
            bt  = int(parsed.get('budget_total', 0) or 0)
            ppl = max(1, int(parsed.get('people', 1) or 1))
            dys = max(1, int(parsed.get('days',   1) or 1))
            parsed['budget_pref'] = _calc_budget_pref(bt, ppl, dys)

            _RICH_KW =['不差钱','充裕','奢华','随便花','不限预算','高端','豪华',
                        '土豪','预算充足','随便','不限','预算不限']
            _POOR_KW =['穷游','省钱','节俭','便宜','省着','预算少',
                        '预算有限','没什么钱','手头紧']

            if parsed['budget_pref'] in ('ultra_low', 'low') and bt > 0:
                print(f"🔒 数字预算锁定: ¥{bt}/{ppl}人/{dys}天 → {parsed['budget_pref']}")
            else:
                for kw in _RICH_KW:
                    if kw in text:
                        parsed['budget_pref'] = 'high'
                        print(f"✅ 关键词[{kw}]→ budget_pref=high")
                        break
                else:
                    for kw in _POOR_KW:
                        if kw in text:
                            parsed['budget_pref'] = 'low'
                            print(f"✅ 关键词[{kw}]→ budget_pref=low")
                            break

            print(f"✅ 意图解析成功({elapsed:.1f}s): {parsed}")
            self._set_intent_cache(text, parsed)
            return parsed
        except json.JSONDecodeError:
            print("⚠️ JSON解析失败，降级规则解析")
            return self._rule_based_parse(text)
        except Exception as e:
            print(f"⚠️ 意图解析异常: {e}")
            return self._rule_based_parse(text)


    def _rule_based_parse(self, text: str) -> dict:
        print("🔧 启用规则兜底解析...")
        result = {
            "city": "", "days": 3, "people": 1,
            "budget_total": 0, "budget_pref": "normal",
            "tags": "风景", "must_visit": ""
        }

        # ── 中文数字转阿拉伯数字 ──────────────────────────────────────
        CN_NUM_MAP = {
            '零':0,'一':1,'两':2,'二':2,'三':3,'四':4,'五':5,
            '六':6,'七':7,'八':8,'九':9,'十':10
        }
        def cn_to_int(cn_str):
            """把'七''三''两'等单字中文数字转为整数，不处理复杂数字"""
            if cn_str.isdigit():
                return int(cn_str)
            return CN_NUM_MAP.get(cn_str, None)

        # ── 文化别称/地理别称 → 城市映射 ────────────────────────────
        CULTURAL_ALIAS = {
            # ── 山东 ────────────────────────────────────────────────────
            '辛弃疾': '济南', '辛弃疾故乡': '济南', '辛弃疾故里': '济南',
            '辛弃疾的故乡': '济南', '辛弃疾的故里': '济南', '稼轩': '济南',
            '孔子故乡': '曲阜', '孔孟之乡': '曲阜', '孔子故里': '曲阜',
            '孔子': '曲阜', '孔庙': '曲阜', '论语故乡': '曲阜',
            # ★ 核心修复：蒲松龄/聊斋志异 → 淄博
            '蒲松龄': '淄博', '蒲松龄故乡': '淄博', '蒲松龄故里': '淄博',
            '蒲松龄的故乡': '淄博', '聊斋志异': '淄博', '聊斋': '淄博',
            '鬼狐传说': '淄博', '狐仙故乡': '淄博', '淄博烧烤': '淄博',
            '齐国故都': '淄博', '齐文化': '淄博',
            '水浒传': '梁山', '梁山好汉': '梁山', '宋江': '梁山',
            '诸葛亮故里': '临沂', '诸葛亮出生地': '临沂',
            # ── 四川 ────────────────────────────────────────────────────
            '苏轼故乡': '眉山', '三苏故里': '眉山', '苏轼故里': '眉山',
            '苏东坡': '眉山', '苏轼': '眉山',
            '李白故乡': '江油', '诗仙故里': '江油', '李白故里': '江油',
            '李白': '江油', '李白出生地': '江油',
            '杜甫草堂': '成都', '天府之国': '成都', '杜甫': '成都',
            '武侯祠': '成都', '诸葛亮成都': '成都',
            # ── 浙江 ────────────────────────────────────────────────────
            '人间天堂': '杭州', '上有天堂下有苏杭': '杭州',
            '白蛇传': '杭州', '许仙白娘子': '杭州', '西湖': '杭州',
            '岳飞庙': '杭州', '岳王庙': '杭州',
            '王羲之': '绍兴', '兰亭集序': '绍兴', '鲁迅故里': '绍兴',
            '鲁迅': '绍兴', '兰亭': '绍兴',
            '梁山伯祝英台': '宁波', '梁祝故事': '宁波',
            # ── 广西 ────────────────────────────────────────────────────
            '山水甲天下': '桂林', '桂林山水': '桂林',
            # ── 陕西 ────────────────────────────────────────────────────
            '西游记取经出发地': '西安', '丝绸之路起点': '西安',
            '长恨歌': '西安', '华清池': '西安', '唐僧取经': '西安',
            '兵马俑': '西安', '大唐盛世': '西安',
            # ── 湖北 ────────────────────────────────────────────────────
            '赤壁之战': '赤壁', '赤壁': '赤壁',
            '黄鹤楼': '武汉', '崔颢': '武汉',
            '屈原故里': '宜昌', '秭归': '宜昌', '屈原': '宜昌',
            '三峡大坝': '宜昌',
            # ── 湖南 ────────────────────────────────────────────────────
            '八百里洞庭': '岳阳', '洞庭湖': '岳阳', '岳阳楼': '岳阳',
            '范仲淹': '岳阳',
            '毛泽东故里': '韶山', '毛主席故里': '韶山', '韶山': '韶山',
            # ── 江西 ────────────────────────────────────────────────────
            '滕王阁': '南昌', '王勃': '南昌',
            '景德镇瓷器': '景德镇', '千年瓷都': '景德镇',
            # ── 安徽 ────────────────────────────────────────────────────
            '醉翁亭': '滁州', '欧阳修': '滁州',
            '徽州': '黄山', '皖南古村': '黄山',
            # ── 河南 ────────────────────────────────────────────────────
            '岳飞故里': '汤阴', '花木兰故里': '商丘',
            '包公': '开封', '包拯': '开封', '清明上河图': '开封',
            '少林寺': '郑州',
            # ── 北京 ────────────────────────────────────────────────────
            '曹雪芹故里': '北京', '红楼梦作者故里': '北京',
            # ── 云南 ────────────────────────────────────────────────────
            '茶马古道': '大理', '南诏国': '大理',
            # ── 山西 ────────────────────────────────────────────────────
            '关羽故里': '运城', '关羽': '运城', '解州': '运城',
            '晋商故里': '平遥', '平遥古城': '平遥',
            # ── 湖北/河北 ────────────────────────────────────────────────
            '赵州桥': '石家庄', '保定直隶': '保定',
            # ★ 新增：近现代历史人物故乡映射（支持模糊查询）
            '蒋介石': '奉化', '蒋介石故乡': '奉化', '蒋介石故里': '奉化',
            '蒋介石的故乡': '奉化', '蒋介石出生地': '奉化', '蒋中正': '奉化',
            '毛泽东': '韶山', '毛泽东故乡': '韶山', '毛泽东故里': '韶山',
            '毛泽东的故乡': '韶山', '毛主席': '韶山', '毛主席故乡': '韶山',
            '周恩来': '淮安', '周恩来故乡': '淮安', '周恩来故里': '淮安',
            '周恩来的故乡': '淮安', '周总理': '淮安',
            '邓小平': '广安', '邓小平故乡': '广安', '邓小平故里': '广安',
            '邓小平的故乡': '广安', '邓公': '广安',
            '孙中山': '中山', '孙中山故乡': '中山', '孙中山故里': '中山',
            '孙中山的故乡': '中山', '孙文': '中山', '孙中山出生地': '中山',
            '朱德': '仪陇', '朱德故乡': '仪陇', '朱德故里': '仪陇',
            '朱德的故乡': '仪陇', '朱德出生地': '仪陇',
            '陈独秀': '安庆', '陈独秀故乡': '安庆', '陈独秀故里': '安庆',
            '陈独秀的故乡': '安庆',
            '李大钊': '乐亭', '李大钊故乡': '乐亭', '李大钊故里': '乐亭',
            '李大钊的故乡': '乐亭',
            '陈毅': '乐安', '陈毅故乡': '乐安', '陈毅故里': '乐安',
            '陈毅的故乡': '乐安',
            '彭德怀': '湘潭', '彭德怀故乡': '湘潭', '彭德怀故里': '湘潭',
            '彭德怀的故乡': '湘潭',
            '林彪': '武汉', '林彪故乡': '武汉', '林彪故里': '武汉',
            '林彪的故乡': '武汉',
            '徐向前': '五台', '徐向前故乡': '五台', '徐向前故里': '五台',
            '聂荣臻': '灵寿', '聂荣臻故乡': '灵寿', '聂荣臻故里': '灵寿',
            '叶剑英': '梅州', '叶剑英故乡': '梅州', '叶剑英故里': '梅州',
            '粟裕': '会同', '粟裕故乡': '会同', '粟裕故里': '会同',
            '黄克诚': '永顺', '黄克诚故乡': '永顺', '黄克诚故里': '永顺',
            '罗荣桓': '衡阳', '罗荣桓故乡': '衡阳', '罗荣桓故里': '衡阳',
            '许世友': '新县', '许世友故乡': '新县', '许世友故里': '新县',
            '陶铸': '祁阳', '陶铸故乡': '祁阳', '陶铸故里': '祁阳',
            '康生': '苏州', '康生故乡': '苏州', '康生故里': '苏州',
            '华国锋': '交城', '华国锋故乡': '交城', '华国锋故里': '交城',
            '江泽民': '扬州', '江泽民故乡': '扬州', '江泽民故里': '扬州',
            '胡锦涛': '天津', '胡锦涛故乡': '天津', '胡锦涛故里': '天津',
            '习近平': '富平', '习近平故乡': '富平', '习近平故里': '富平',
            # ★ 新增：航天员故乡映射
            '杨利伟': '辽阳', '杨利伟故乡': '辽阳', '杨利伟故里': '辽阳',
            '杨利伟的故乡': '辽阳', '杨利伟出生地': '辽阳',
            '聂海胜': '张家界', '聂海胜故乡': '张家界', '聂海胜故里': '张家界',
            '景海鹏': '太原', '景海鹏故乡': '太原', '景海鹏故里': '太原',
            '翟志刚': '哈尔滨', '翟志刚故乡': '哈尔滨', '翟志刚故里': '哈尔滨',
            '刘伯明': '吉林', '刘伯明故乡': '吉林', '刘伯明故里': '吉林',
            '王亚平': '烟台', '王亚平故乡': '烟台', '王亚平故里': '烟台',
            '张晓光': '哈尔滨', '张晓光故乡': '哈尔滨', '张晓光故里': '哈尔滨',
            '陈冬': '北京', '陈冬故乡': '北京', '陈冬故里': '北京',
            '刘旺': '吉林', '刘旺故乡': '吉林', '刘旺故里': '吉林',
            '刘洋': '郑州', '刘洋故乡': '郑州', '刘洋故里': '郑州',
            # ★ 新增：科学家故乡映射
            '袁隆平': '长沙', '袁隆平故乡': '长沙', '袁隆平故里': '长沙',
            '钱学森': '杭州', '钱学森故乡': '杭州', '钱学森故里': '杭州',
            '邓稼先': '安庆', '邓稼先故乡': '安庆', '邓稼先故里': '安庆',
            '钱三强': '浙江', '钱三强故乡': '浙江', '钱三强故里': '浙江',
            '李四光': '黄冈', '李四光故乡': '黄冈', '李四光故里': '黄冈',
            '华罗庚': '金华', '华罗庚故乡': '金华', '华罗庚故里': '金华',
            '竺可桢': '绍兴', '竺可桢故乡': '绍兴', '竺可桢故里': '绍兴',
            '茅以升': '绍兴', '茅以升故乡': '绍兴', '茅以升故里': '绍兴',
        }
        for alias, city_name in CULTURAL_ALIAS.items():
            if alias in text:
                result['city'] = city_name
                print(f"🔎 文化别称识别: [{alias}] → [{city_name}]")
                break

        PROVINCE_MAP = {
            '云南':'丽江','贵州':'贵阳','西藏':'拉萨','新疆':'乌鲁木齐',
            '内蒙古':'呼和浩特','甘肃':'兰州','宁夏':'银川','青海':'西宁',
            '广西':'桂林','四川':'成都','湖南':'长沙','湖北':'武汉',
            '陕西':'西安','山东':'青岛','江苏':'南京','浙江':'杭州',
            '福建':'厦门','广东':'广州','海南':'三亚','黑龙江':'哈尔滨',
        }
        for prov, city_name in PROVINCE_MAP.items():
            if prov in text:
                result['city'] = city_name
                break
        if not result['city']:
            KNOWN_CITIES =[
                '北京','上海','广州','深圳','成都','西安','杭州','南京','武汉','重庆',
                '厦门','苏州','丽江','大理','桂林','三亚','青岛','哈尔滨','拉萨','敦煌',
                '张家界','黄山','天津','昆明','贵阳','洛阳','扬州','无锡','大连','沈阳','珠海',
                '乌鲁木齐','喀什','吐鲁番','伊宁','阿勒泰','喀纳斯','库车','和田','克拉玛依',
                '日喀则','林芝','西宁','张掖','嘉峪关','九寨沟','稻城',
                # 补充常见城市（原列表缺失）
                '济南','淄博','烟台','威海','临沂','菏泽','泰安','曲阜','潍坊','临淄',
                '眉山','江油','绵阳','泸州','宜宾','自贡','攀枝花','德阳',
                '南昌','赣州','景德镇','婺源','庐山','九江',
                '长春','吉林','延吉','牡丹江','佳木斯',
                '呼伦贝尔','通辽','赤峰','鄂尔多斯',
                '汤阴','商丘','开封','郑州','安阳','新乡',
                '滁州','合肥','黄山','宣城','芜湖','池州',
                '温州','宁波','绍兴','舟山','台州','嘉兴','金华',
                '福州','泉州','莆田','漳州',
                '柳州','梧州','北海','防城港',
                '遵义','铜仁','凯里','荔波',
                '丽水','文山','保山','普洱','玉溪','临沧',
                '嘉峪关','武威','天水','平凉','庆阳',
                '乐山','雅安','康定','甘孜','阿坝',
            ]
            for c in KNOWN_CITIES:
                if c in text:
                    result['city'] = c
                    break
        if not result['city']:
            m = re.search(r'去([\u4e00-\u9fa5]{2,4})(?:玩|游|旅游|旅行)', text)
            if m:
                result['city'] = m.group(1).replace('市', '')
        # 🚀 修复：支持"周"的表述（一周=7天，两周=14天，但限制最多10天）
        week_match = re.search(r'([零一两二三四五六七八九十])\s*周', text)
        if week_match:
            week_val = cn_to_int(week_match.group(1))
            if week_val is not None:
                days_from_week = week_val * 7
                result['days'] = max(1, min(days_from_week, 10))
                print(f"🔢 周数识别: [{week_match.group(1)}周] → {days_from_week}天 (限制为{result['days']}天)")
        
        # 数字天数识别（修复：正确的条件判断）
        if result['days'] == 3:  # 如果还是默认的3天，尝试识别
            dm = re.search(r'(\d+)\s*[天日]', text)
            if dm:
                result['days'] = max(1, min(int(dm.group(1)), 10))
                print(f"🔢 数字天数识别: [{dm.group(1)}天] → {result['days']}天")
            else:
                # 支持中文数字天数，如"七天""三天""两天"
                cn_dm = re.search(r'([零一两二三四五六七八九十])\s*[天日]', text)
                if cn_dm:
                    cn_val = cn_to_int(cn_dm.group(1))
                    if cn_val is not None:
                        result['days'] = max(1, min(cn_val, 10))
                        print(f"🔢 中文天数识别: [{cn_dm.group(1)}天] → {result['days']}天")
        if re.search(r'带.{0,3}父母|一家三口|全家|三口之家', text):
            result['people'] = 3
        elif re.search(r'带.{0,3}朋友|两个人|二人|情侣|两人', text):
            result['people'] = 2
        elif re.search(r'独自|单独|一个人|我自己', text):
            result['people'] = 1
        else:
            pm = re.search(r'(\d+)\s*人', text)
            if pm:
                result['people'] = max(1, min(int(pm.group(1)), 20))

        _RICH_KW =['不差钱', '充裕', '奢华', '随便花', '不限预算', '高端', '豪华', '土豪', '预算充足', '随便', '不限']
        _POOR_KW =['穷游', '省钱', '节俭', '便宜', '省着', '没什么钱', '手头紧', '预算有限']

        hit_rich = any(kw in text for kw in _RICH_KW)
        hit_poor = any(kw in text for kw in _POOR_KW)

        bm = re.search(r'(?:预算|就|共|总共|一共|花费|花)\s*[约]?\s*(\d+)\s*([元块万]?)', text)
        if not bm:
            bm = re.search(r'(\d+)\s*[元块]\s*(?:预算|钱)', text)
        numeric_budget = 0
        if bm:
            numeric_budget = int(bm.group(1))
            if bm.group(2) == '万':
                numeric_budget *= 10000

        if numeric_budget > 0:
            result['budget_total'] = numeric_budget
            num_pref = _calc_budget_pref(numeric_budget, result['people'], result['days'])
            result['budget_pref'] = num_pref
            if num_pref in ('ultra_low', 'low'):
                pass
            elif hit_rich:
                result['budget_total'] = 0
                result['budget_pref']  = 'high'
        elif hit_rich:
            result['budget_total'] = 0
            result['budget_pref']  = 'high'
        elif hit_poor:
            result['budget_pref'] = 'low'

        tag_map = {
            '美食':'美食','吃':'美食','小吃':'美食',
            '历史':'历史','古':'历史','文化':'历史',
            '风景':'风景','自然':'自然','山水':'风景','草原':'自然',
            '网红':'网红','打卡':'网红','拍照':'网红',
            '冰雕':'风景','冰雪':'风景','滑雪':'风景',
        }
        tags_found =[]
        for kw, tag in tag_map.items():
            if kw in text and tag not in tags_found:
                tags_found.append(tag)
        if tags_found:
            result['tags'] = ','.join(tags_found)
        # ── 如果规则解析未能识别城市，尝试LLM知识库查询 ──────────────
        if not result["city"] and ("故乡" in text or "故里" in text or "出生地" in text or "籍贯" in text or "的故" in text):
            # 提取可能的人名（在"的故乡"、"故里"等关键词前的词）
            person_match = re.search(r'([一-龥]{2,4})(?:的)?(?:故乡|故里|出生地|籍贯)', text)
            if person_match:
                person_name = person_match.group(1)
                kb_result = self.query_knowledge_base(f"{person_name}的故乡在哪里")
                if kb_result and kb_result != "未知":
                    result["city"] = kb_result
                    print(f"✅ LLM知识库识别: [{person_name}] → [{kb_result}]")

        print(f"🔧 规则解析结果: {result}")
        return result

    def fallback(self, city):
        return (f"欢迎来到{city}！这里风景优美，美食丰富。"
                f"建议穿舒适运动鞋，注意防晒补水，祝旅途愉快！")



    def query_knowledge_base(self, query: str, timeout: int = 8) -> str:
        """LLM知识库查询：处理某人的故乡在哪里这类模糊查询"""
        if not self.client:
            return ""
        
        prompt = (
            "你是一个中国地理和历史知识专家。请根据以下问题，输出对应的城市名。\n"
            f"问题：{query}\n"
            "\n"
            "回答规则：\n"
            "1. 如果问题涉及某人的故乡、出生地、籍贯、故里，请输出该人的出生地或籍贯所在的城市名\n"
            "2. 如果问题涉及某个地点或景点，请输出该地点所在的城市名\n"
            "3. 如果问题涉及某个历史事件或文化，请输出相关的主要城市名\n"
            "4. 输出格式：只输出城市名，不要加市字，不要任何其他文字或解释\n"
            "5. 如果无法确定，输出未知\n"
            "\n"
            "示例：\n"
            "- 问题：毛泽东的故乡在哪里 → 回答：韶山\n"
            "- 问题：蒋介石故里 → 回答：奉化\n"
            "- 问题：去杨利伟的故乡玩 → 回答：辽阳"
        )
        try:
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个中国地理和历史知识专家。回答要简洁准确。"},
                    {"role": "user",   "content": prompt}
                ],
                temperature=0.0,
                max_tokens=20,
                timeout=timeout,
                extra_body=_ollama_extra(20, task="intent", num_ctx=512),
            )
            answer = _clean_llm_output(response.choices[0].message.content).strip()
            answer = answer.replace('市', '').replace(' ', '').replace('\n', '')
            if answer and answer != "未知" and len(answer) <= 10:
                print(f"🧠 LLM知识库查询: [{query}] → [{answer}]")
                return answer
        except Exception as e:
            print(f"⚠️ LLM知识库查询失败({query}): {e}")
        return ""



llm_service = LLM_Service()

class SmartBudgetAI:
    def __init__(self, city, days, people, budget_pref='normal', budget_total=0):
        self.city         = city
        self.days         = int(days)
        self.people       = int(people)
        self.pref         = budget_pref
        self.budget_total = int(budget_total or 0)
        self.is_tier_1    = any(c in city for c in['北京','上海','广州','深圳','香港','澳门'])

    def calculate_total(self, ticket_cost):
        rooms  = math.ceil(self.people / 2)
        nights = self.days - 1 if self.days > 1 else 1
        TIERS  = {
            'ultra_low': (30  if self.is_tier_1 else 25,   25,  8 * self.people),
            'low':       (70  if self.is_tier_1 else 55,   55,  15 * self.people),
            'normal':    (320 if self.is_tier_1 else 220,  120, 60 + 8 * self.people),
            'high':      (1000 if self.is_tier_1 else 700, 350, 100 * math.ceil(self.people / 4)),
        }
        h_unit, f_unit, t_unit = TIERS.get(self.pref, TIERS['normal'])
        tickets        = round(ticket_cost * self.people)
        hotel_base     = h_unit * rooms * nights
        food_base      = f_unit * self.people * self.days
        transport_base = t_unit * self.days

        if self.budget_total > 0:
            per_ppd = self.budget_total / self.people / self.days
            if per_ppd <= 60:
                capped_tickets = min(tickets, round(self.budget_total * 0.10))
                remaining = max(self.budget_total - capped_tickets, 0)
                hotel     = round(remaining * 0.42)
                food      = round(remaining * 0.38)
                transport = max(remaining - hotel - food, self.days * 5)
                total     = hotel + food + transport + capped_tickets
                if total > self.budget_total:
                    food = max(food - (total - self.budget_total), self.days * 5)
                    total = hotel + food + transport + capped_tickets
                tickets   = capped_tickets   
            elif per_ppd <= 200:
                capped_tickets = min(tickets, round(self.budget_total * 0.15))
                remaining = max(self.budget_total - capped_tickets, 0)
                base_sum  = hotel_base + food_base + transport_base
                scale     = (remaining / base_sum) if base_sum > 0 else 1.0
                min_hotel = round(remaining * 0.30)
                min_food  = round(remaining * 0.25)
                hotel     = max(round(hotel_base * scale),     min_hotel)
                food      = max(round(food_base  * scale),     min_food)
                transport = max(round(transport_base * scale), self.days * 8)
                if hotel + food + transport > remaining:
                    ratio = remaining / (hotel + food + transport)
                    hotel     = round(hotel     * ratio)
                    food      = round(food      * ratio)
                    transport = max(remaining - hotel - food, self.days * 8)
                total   = hotel + food + transport + capped_tickets
                tickets = capped_tickets
            else:
                remaining = max(self.budget_total - tickets, self.budget_total * 0.3)
                base_sum  = hotel_base + food_base + transport_base
                scale     = (remaining / base_sum) if base_sum > 0 else 1.0
                min_hotel = max(50 * rooms * nights, round(remaining * 0.25))
                min_food  = max(30 * self.people * self.days, round(remaining * 0.20))
                hotel     = max(round(hotel_base     * scale), min_hotel)
                food      = max(round(food_base      * scale), min_food)
                transport = max(round(transport_base * scale), 10 * self.days)
                total     = hotel + food + transport + tickets
        else:
            hotel     = round(hotel_base)
            food      = round(food_base)
            transport = round(transport_base)
            total     = hotel + food + transport + tickets

        over_budget = (self.budget_total > 0 and total > self.budget_total * 1.05)
        budget_gap  = max(0, total - self.budget_total) if self.budget_total > 0 else 0
        per_ppd_val = self.budget_total / self.people / self.days if self.budget_total > 0 else 0
        return {
            "hotel":          hotel,
            "hotel_desc":     f"{rooms}间 x {nights}晚",
            "food":           food,
            "transport":      transport,
            "tickets":        tickets,
            "total":          total,
            "avg_per_person": round(total / self.people),
            "over_budget":    over_budget,
            "user_budget":    self.budget_total,
            "budget_gap":     budget_gap,
            "per_ppd":        round(per_ppd_val),  
        }


# ==========================================
# 🌍 经典景点知识库（含完整新疆数据）
# ==========================================
CLASSIC_SPOTS = {
    "北京":["故宫博物院","八达岭长城","颐和园","天坛公园","圆明园","天安门广场",
             "南锣鼓巷","什刹海","鸟巢","国家博物馆","北海公园","景山公园",
             "恭王府","雍和宫","环球度假区"],
    "上海":["外滩","东方明珠","豫园","迪士尼度假区","武康路","南京路步行街",
             "城隍庙","陆家嘴","田子坊","上海科技馆","朱家角古镇","新天地"],
    "西安":["秦始皇兵马俑","大唐不夜城","西安城墙","大雁塔","陕西历史博物馆",
             "回民街","华清宫","钟楼","鼓楼","大唐芙蓉园","永兴坊","碑林博物馆"],
    "成都":["大熊猫繁殖研究基地","宽窄巷子","锦里","武侯祠","杜甫草堂",
             "春熙路","太古里","青城山","都江堰","人民公园","文殊院","金沙遗址博物馆"],
    "重庆":["洪崖洞","磁器口古镇","解放碑","长江索道","武隆天生三桥",
             "大足石刻","李子坝轻轨站","南山一棵树观景台","三峡博物馆","朝天门"],
    "杭州":["西湖","灵隐寺","千岛湖","宋城","西溪湿地","雷峰塔",
             "断桥残雪","河坊街","龙井村","飞来峰","三潭印月","六和塔"],
    "南京":["中山陵","夫子庙","明孝陵","总统府","玄武湖","秦淮河",
             "南京博物院","侵华日军南京大屠杀遇难同胞纪念馆","鸡鸣寺",
             "栖霞山","牛首山","老门东","紫金山","雨花台"],
    "广州":["广州塔","沙面","陈家祠","白云山","长隆旅游度假区",
             "北京路步行街","上下九步行街","越秀公园","珠江夜游","中山纪念堂"],
    "深圳":["世界之窗","欢乐谷","东部华侨城","大梅沙海滨公园","莲花山公园",
             "深圳湾公园","甘坑客家小镇","锦绣中华","仙湖植物园"],
    "厦门":["鼓浪屿","南普陀寺","厦门大学","曾厝垵","环岛路",
             "中山路步行街","胡里山炮台","集美学村","植物园","沙坡尾"],
    "三亚":["亚龙湾","天涯海角","蜈支洲岛","南山文化旅游区","大东海",
             "鹿回头","呀诺达雨林","海棠湾","千古情景区"],
    "丽江":["丽江古城","玉龙雪山","束河古镇","泸沽湖","蓝月谷",
             "拉市海","黑龙潭公园","木府","白沙古镇"],
    "大理":["洱海","大理古城","崇圣寺三塔","双廊古镇","苍山",
             "喜洲古镇","南诏风情岛","蝴蝶泉"],
    "桂林":["漓江","阳朔西街","象鼻山","龙脊梯田","两江四湖",
             "银子岩","遇龙河","十里画廊","芦笛岩","日月双塔"],
    "苏州":["拙政园","虎丘","周庄古镇","留园","寒山寺","平江路",
             "山塘街","狮子林","同里古镇","金鸡湖","苏州博物馆"],
    "武汉":["黄鹤楼","东湖","武汉大学","户部巷","长江大桥",
             "湖北省博物馆","江汉路步行街","昙华林","归元寺"],
    "长沙":["橘子洲","岳麓山","太平街","湖南省博物馆","天心阁",
             "坡子街","火宫殿","岳麓书院"],
    "青岛":["栈桥","八大关","崂山","金沙滩","五四广场",
             "信号山公园","青岛啤酒博物馆","小鱼山","奥帆中心","劈柴院"],
    "哈尔滨":["中央大街","圣索菲亚大教堂","太阳岛","冰雪大世界",
               "松花江","哈尔滨极地馆","老道外","东北虎林园","防洪纪念塔"],
    "拉萨":["布达拉宫","大昭寺","八廓街","纳木错","罗布林卡",
             "色拉寺","哲蚌寺","西藏博物馆"],
    "洛阳":["龙门石窟","白马寺","老君山","洛阳博物馆","丽景门",
             "洛邑古城","隋唐洛阳城","关林"],
    "开封":["清明上河园","龙亭公园","铁塔公园","大相国寺","包公祠",
             "开封府","鼓楼夜市"],
    "济南":["趵突泉","大明湖","千佛山","黑虎泉","泉城广场",
             "灵岩寺","红叶谷","百脉泉公园","五龙潭","辛弃疾纪念祠"],
    "曲阜":["孔庙","孔府","孔林","颜庙","尼山圣境",
             "孔子博物馆","周公庙"],
    "眉山":["三苏祠","瓦屋山","彭祖山","老峨山","东坡湖"],
    "江油":["李白纪念馆","窦团山","云岩寺","佛爷洞","江油李白故里"],
    "敦煌":["莫高窟","鸣沙山月牙泉","雅丹国家地质公园","玉门关",
             "阳关","敦煌古城","沙洲夜市"],
    "张家界":["张家界国家森林公园","天门山","玻璃桥","黄龙洞",
               "宝峰湖","天子山","袁家界"],
    "黄山":["黄山风景区","宏村","西递","屯溪老街","翡翠谷"],
    "天津":["天津之眼","五大道","古文化街","意式风情街","瓷房子",
             "海河","天津博物馆","西开教堂"],
    "昆明":["滇池","石林","翠湖公园","金殿公园","西山龙门",
             "云南民族村","官渡古镇"],
    "贵阳":["黄果树瀑布","青岩古镇","甲秀楼","花溪公园",
             "黔灵山公园","西江千户苗寨"],
    "福州":["三坊七巷","鼓山","西湖公园","林则徐纪念馆","上下杭"],
    "无锡":["鼋头渚","灵山大佛","拈花湾","惠山古镇","南长街","蠡园"],
    "扬州":["瘦西湖","个园","何园","东关街","大明寺","文昌阁"],
    "沈阳":["沈阳故宫","张氏帅府","北陵公园","九一八历史博物馆","中街"],
    "大连":["星海广场","老虎滩海洋公园","金石滩","棒棰岛","渔人码头","滨海路"],
    "珠海":["长隆海洋王国","情侣路","圆明新园","东澳岛","外伶仃岛"],
    "泰安":["泰山","岱庙","天外村","红门","南天门"],
    "乐山":["乐山大佛","峨眉山","东方佛都","嘉定坊"],
    "九寨沟":["九寨沟风景区","黄龙风景区","五彩池","诺日朗瀑布"],
    "呼和浩特":["大召寺","内蒙古博物院","昭君墓","席力图召","塞上老街"],
    "兰州":["中山桥","白塔山公园","黄河母亲雕塑","甘肃省博物馆","正宁路夜市"],
    "银川":["西夏王陵","镇北堡西部影城","沙湖","水洞沟","南关清真大寺"],
    "南宁":["青秀山","南宁动物园","广西民族博物馆","中山路美食街","大明山"],
    "海口":["骑楼老街","假日海滩","五公祠","万绿园","火山口地质公园"],
    "乌鲁木齐":["天山天池","新疆国际大巴扎","新疆维吾尔自治区博物馆","南山旅游区",
                 "水磨沟风景区","红山公园","燕儿窝公园","人民公园",
                 "二道桥民族风情街","白杨沟景区"],
    "喀什":["喀什古城","艾提尕尔清真寺","香妃墓","高台民居","帕米尔高原",
             "慕士塔格峰","卡拉库里湖","塔什库尔干石头城"],
    "吐鲁番":["火焰山","葡萄沟","交河故城","坎儿井乐园","柏孜克里克千佛洞",
               "高昌故城","库木塔格沙漠","苏公塔"],
    "喀纳斯":["喀纳斯湖","禾木村","白哈巴村","神仙湾","月亮湾",
               "卧龙湾","贾登峪","喀纳斯景区"],
    "伊宁":["伊犁河谷薰衣草庄园","那拉提风景区","喀拉峻草原","特克斯八卦城",
             "赛里木湖","惠远古城","霍尔果斯口岸"],
    "阿勒泰":["可可托海景区","额尔齐斯河","五彩滩","布尔津诺言小镇",
               "将军山滑雪场"],
    "库车":["库车大峡谷","克孜尔千佛洞","苏巴什佛寺遗址","库车王府"],
    "克拉玛依":["魔鬼城（乌尔禾）","世界魔鬼城","克拉玛依河"],
    "和田":["和田玉石市场","玉龙喀什河","达瓦昆沙漠旅游区","尼雅遗址"],
    "日喀则":["珠穆朗玛峰大本营","扎什伦布寺","卡若拉冰川","江孜宗山抗英遗址"],
    "林芝":["南迦巴瓦峰","雅鲁藏布大峡谷","鲁朗林海","巴松措","波密桃花"],
    "西宁":["青海湖","茶卡盐湖","塔尔寺","年保玉则","坎布拉国家地质公园"],
    "张掖":["张掖丹霞地貌","马蹄寺","山丹军马场","张掖国家湿地公园"],
    "嘉峪关":["嘉峪关关城","悬壁长城","讨赖河大峡谷","长城第一墩"],
    "稻城":["稻城亚丁","仙乃日","洛绒牛场","牛奶海","五色海"],
    "香格里拉":["普达措国家公园","独克宗古城","松赞林寺","虎跳峡","碧塔海"],
    # ── 🌍 国际热门城市 ──────────────────────────────────────────────
    "纽约":["自由女神像","中央公园","帝国大厦","时代广场","大都会艺术博物馆",
             "布鲁克林大桥","高线公园","洛克菲勒中心","百老汇","第五大道"],
    "巴黎":["埃菲尔铁塔","卢浮宫","香榭丽舍大道","凯旋门","巴黎圣母院",
             "凡尔赛宫","蒙马特艺术区","奥赛博物馆","塞纳河游船","马雷区"],
    "东京":["浅草寺","东京塔","新宿御苑","涩谷交叉口","明治神宫",
             "上野公园","银座购物区","台场","秋叶原","迪士尼乐园东京"],
    "伦敦":["大本钟","伦敦眼","大英博物馆","伦敦塔桥","白金汉宫",
             "伦敦塔","海德公园","泰特现代艺术馆","科文特花园","格林威治天文台"],
    "首尔":["景福宫","明洞购物街","N首尔塔","北村韩屋村","东大门设计广场",
             "南山公园","梨泰院","仁寺洞","汉江公园","乐天世界"],
    "新加坡":["滨海湾花园","圣淘沙岛","牛车水","克拉码头","滨海湾金沙",
               "小印度","国家植物园","新加坡动物园","环球影城","乌节路"],
    "迪拜":["哈利法塔","迪拜购物中心","棕榈岛","黄金市集","迪拜博物馆",
             "迪拜滨海","沙漠冒险营地","迪拜溪流","全球村","帆船酒店"],
    "曼谷":["大皇宫","玉佛寺","卧佛寺","郑王庙","考山路",
             "水上市场","暹罗购物区","湄南河游船","恰图恰周末市场","考山路夜市"],
}

# ==========================================
# 🏔️ 内置自然景点数据库（含精确坐标）
# ==========================================
BUILTIN_SPOTS_DB = {
    "乌鲁木齐":[
        {"name":"天山天池","tags":"风景,自然","score":4.9,"price":100,"hours":5.0,
         "lat":43.8858,"lng":88.1264,"address":"新疆阜康市","desc_txt":"天山之巅的神秘高山湖泊，世界自然遗产，海拔1910米"},
        {"name":"新疆国际大巴扎","tags":"逛街,文化","score":4.7,"price":0,"hours":2.0,
         "lat":43.7872,"lng":87.6010,"address":"乌鲁木齐市天山区","desc_txt":"丝路风情，新疆最大的民族特色商业街区"},
        {"name":"新疆维吾尔自治区博物馆","tags":"历史,文化","score":4.8,"price":0,"hours":2.5,
         "lat":43.8212,"lng":87.5608,"address":"乌鲁木齐市沙依巴克区","desc_txt":"馆藏丝路文物的新疆历史文化宝库"},
        {"name":"红山公园","tags":"风景,地标","score":4.5,"price":0,"hours":1.5,
         "lat":43.8062,"lng":87.6012,"address":"乌鲁木齐市天山区","desc_txt":"俯瞰乌鲁木齐全景的城市公园"},
        {"name":"水磨沟风景区","tags":"风景,自然","score":4.6,"price":15,"hours":3.0,
         "lat":43.8195,"lng":87.6430,"address":"乌鲁木齐市水磨沟区","desc_txt":"城市近郊自然风景区，温泉胜地"},
        {"name":"南山旅游区","tags":"风景,自然","score":4.8,"price":50,"hours":5.0,
         "lat":43.4680,"lng":87.1750,"address":"乌鲁木齐市乌鲁木齐县","desc_txt":"雪山草地相映成趣的高山牧场"},
        {"name":"二道桥民族风情街","tags":"逛街,文化","score":4.6,"price":0,"hours":1.5,
         "lat":43.7852,"lng":87.5892,"address":"乌鲁木齐市天山区","desc_txt":"感受维吾尔族民俗风情"},
        {"name":"白杨沟景区","tags":"风景,自然","score":4.7,"price":30,"hours":4.0,
         "lat":43.5580,"lng":87.9670,"address":"乌鲁木齐市乌鲁木齐县","desc_txt":"天山深处的原始森林峡谷"},
    ],
    "喀什":[
        {"name":"喀什古城","tags":"历史,文化","score":4.9,"price":0,"hours":3.0,
         "lat":39.4763,"lng":75.9898,"address":"喀什市","desc_txt":"中国保存最完整的古伊斯兰城市，2000年历史"},
        {"name":"艾提尕尔清真寺","tags":"历史,宗教","score":4.8,"price":15,"hours":1.5,
         "lat":39.4772,"lng":75.9887,"address":"喀什市解放北路","desc_txt":"中国最大清真寺之一，始建于1442年"},
        {"name":"帕米尔高原","tags":"风景,自然","score":4.9,"price":0,"hours":8.0,
         "lat":37.8000,"lng":75.2000,"address":"塔什库尔干塔吉克自治县","desc_txt":"世界屋脊，平均海拔4500米"},
        {"name":"慕士塔格峰","tags":"风景,自然","score":4.9,"price":0,"hours":6.0,
         "lat":38.2700,"lng":75.1150,"address":"阿克陶县","desc_txt":"冰山之父，海拔7546米"},
        {"name":"卡拉库里湖","tags":"风景,自然","score":4.9,"price":50,"hours":4.0,
         "lat":38.4333,"lng":75.0500,"address":"阿克陶县","desc_txt":"帕米尔高原宝石湖泊"},
        {"name":"高台民居","tags":"历史,文化","score":4.7,"price":30,"hours":2.0,
         "lat":39.4862,"lng":75.9988,"address":"喀什市吐曼河东岸","desc_txt":"2000年历史的维吾尔族民居建筑群"},
        {"name":"香妃墓","tags":"历史,文化","score":4.7,"price":30,"hours":1.5,
         "lat":39.5260,"lng":75.8830,"address":"喀什市浩罕村","desc_txt":"伊斯兰教麻扎建筑典范"},
        {"name":"塔什库尔干石头城","tags":"历史,文化","score":4.7,"price":30,"hours":2.0,
         "lat":37.7700,"lng":75.2300,"address":"塔什库尔干塔吉克自治县","desc_txt":"丝绸之路上的千年古堡"},
    ],
    "吐鲁番":[
        {"name":"火焰山","tags":"风景,自然","score":4.8,"price":60,"hours":3.0,
         "lat":42.8560,"lng":89.5080,"address":"吐鲁番市高昌区","desc_txt":"西游记原型地，地表温度高达摄氏70度"},
        {"name":"葡萄沟","tags":"风景,自然","score":4.8,"price":60,"hours":3.0,
         "lat":42.9630,"lng":89.2320,"address":"吐鲁番市高昌区","desc_txt":"丝路绿洲，百余种葡萄品种"},
        {"name":"交河故城","tags":"历史,文化","score":4.9,"price":70,"hours":2.5,
         "lat":42.9340,"lng":89.0360,"address":"吐鲁番市高昌区","desc_txt":"世界最大最古老的生土建筑城市"},
        {"name":"坎儿井乐园","tags":"历史,文化","score":4.7,"price":50,"hours":2.0,
         "lat":42.9350,"lng":89.2060,"address":"吐鲁番市高昌区","desc_txt":"古代最伟大水利工程"},
        {"name":"柏孜克里克千佛洞","tags":"历史,文化","score":4.7,"price":40,"hours":2.0,
         "lat":42.9220,"lng":89.6170,"address":"吐鲁番市高昌区","desc_txt":"古代佛教石窟艺术宝库"},
        {"name":"高昌故城","tags":"历史,文化","score":4.8,"price":70,"hours":2.5,
         "lat":42.8500,"lng":89.5250,"address":"吐鲁番市高昌区","desc_txt":"古代西域丝路重镇遗址，世界文化遗产"},
        {"name":"库木塔格沙漠","tags":"风景,自然","score":4.8,"price":0,"hours":4.0,
         "lat":40.1470,"lng":88.4350,"address":"鄯善县","desc_txt":"距城市最近的原始沙漠"},
    ],
    "喀纳斯":[
        {"name":"喀纳斯湖","tags":"风景,自然","score":5.0,"price":0,"hours":5.0,
         "lat":48.7440,"lng":87.0460,"address":"阿勒泰地区布尔津县","desc_txt":"传说有湖怪的神秘湖泊，秋季色彩斑斓"},
        {"name":"喀纳斯景区","tags":"风景,自然","score":5.0,"price":246,"hours":8.0,
         "lat":48.7450,"lng":87.0200,"address":"阿勒泰地区布尔津县","desc_txt":"东方瑞士，中国最美的湖泊之一"},
        {"name":"禾木村","tags":"风景,自然","score":4.9,"price":0,"hours":4.0,
         "lat":48.6700,"lng":86.9920,"address":"阿勒泰地区哈巴河县","desc_txt":"中国最美的村庄之一，秋季彩林金黄"},
        {"name":"白哈巴村","tags":"风景,自然","score":4.9,"price":0,"hours":3.0,
         "lat":48.7520,"lng":86.7520,"address":"阿勒泰地区哈巴河县","desc_txt":"中国西北第一村，中俄边境原始村落"},
        {"name":"神仙湾","tags":"风景,自然","score":4.9,"price":0,"hours":2.0,
         "lat":48.6660,"lng":87.0170,"address":"阿勒泰地区布尔津县","desc_txt":"云雾缭绕仿若仙境"},
        {"name":"月亮湾","tags":"风景,自然","score":4.9,"price":0,"hours":2.0,
         "lat":48.6870,"lng":87.0210,"address":"阿勒泰地区布尔津县","desc_txt":"湖湾弯如月牙"},
        {"name":"卧龙湾","tags":"风景,自然","score":4.8,"price":0,"hours":1.5,
         "lat":48.6150,"lng":87.0230,"address":"阿勒泰地区布尔津县","desc_txt":"宛如卧龙盘踞"},
    ],
    "伊宁":[
        {"name":"伊犁河谷薰衣草庄园","tags":"风景,自然","score":4.8,"price":40,"hours":3.0,
         "lat":43.7580,"lng":81.3250,"address":"伊宁市","desc_txt":"中国面积最大的薰衣草种植基地"},
        {"name":"那拉提风景区","tags":"风景,自然","score":4.9,"price":120,"hours":6.0,
         "lat":43.2100,"lng":83.4480,"address":"新源县","desc_txt":"空中草原，世界四大草原之一"},
        {"name":"喀拉峻草原","tags":"风景,自然","score":4.9,"price":80,"hours":6.0,
         "lat":42.8250,"lng":80.8800,"address":"特克斯县","desc_txt":"天山最美草原，世界自然遗产"},
        {"name":"赛里木湖","tags":"风景,自然","score":4.9,"price":60,"hours":5.0,
         "lat":44.6050,"lng":81.1960,"address":"博乐市","desc_txt":"大西洋最后一滴眼泪，天山最大高山湖泊"},
        {"name":"特克斯八卦城","tags":"历史,文化","score":4.7,"price":0,"hours":2.0,
         "lat":43.2172,"lng":81.8385,"address":"特克斯县","desc_txt":"世界上最大最完整的八卦城"},
        {"name":"巩留库尔德宁","tags":"风景,自然","score":4.8,"price":50,"hours":4.0,
         "lat":43.5500,"lng":82.0500,"address":"巩留县","desc_txt":"新疆最美的云杉林"},
    ],
    "阿勒泰":[
        {"name":"可可托海景区","tags":"风景,自然","score":4.9,"price":80,"hours":5.0,
         "lat":47.2000,"lng":89.7720,"address":"阿勒泰地区富蕴县","desc_txt":"世界地质奇观，中国宝石矿产宝库"},
        {"name":"额尔齐斯河","tags":"风景,自然","score":4.8,"price":0,"hours":3.0,
         "lat":47.8440,"lng":88.1200,"address":"阿勒泰市","desc_txt":"中国唯一流入北冰洋的河流"},
        {"name":"五彩滩","tags":"风景,自然","score":4.8,"price":30,"hours":2.0,
         "lat":48.0070,"lng":87.0040,"address":"阿勒泰地区布尔津县","desc_txt":"戈壁上的五彩雅丹地貌"},
        {"name":"将军山滑雪场","tags":"风景,自然","score":4.7,"price":200,"hours":5.0,
         "lat":47.8310,"lng":88.1350,"address":"阿勒泰市","desc_txt":"中国雪都，粉雪著名"},
        {"name":"哈巴河白桦林","tags":"风景,自然","score":4.7,"price":20,"hours":3.0,
         "lat":48.0600,"lng":86.3880,"address":"阿勒泰地区哈巴河县","desc_txt":"金秋白桦林如诗如画"},
    ],
    "库车":[
        {"name":"库车大峡谷","tags":"风景,自然","score":4.8,"price":45,"hours":3.0,
         "lat":41.7700,"lng":82.5680,"address":"阿克苏地区库车市","desc_txt":"红山峡谷雄浑壮美"},
        {"name":"克孜尔千佛洞","tags":"历史,文化","score":4.8,"price":50,"hours":2.5,
         "lat":41.7920,"lng":82.5010,"address":"阿克苏地区库车市","desc_txt":"中国最早大型石窟群"},
        {"name":"天山神秘大峡谷","tags":"风景,自然","score":4.8,"price":45,"hours":3.0,
         "lat":41.7500,"lng":82.9500,"address":"阿克苏地区库车市","desc_txt":"红色山体幽深峡谷"},
        {"name":"库车王府","tags":"历史,文化","score":4.6,"price":60,"hours":1.5,
         "lat":41.7196,"lng":82.9644,"address":"阿克苏地区库车市","desc_txt":"维吾尔王室历史遗迹"},
    ],
    "克拉玛依":[
        {"name":"魔鬼城（乌尔禾）","tags":"风景,自然","score":4.9,"price":60,"hours":4.0,
         "lat":45.8070,"lng":85.4720,"address":"克拉玛依市乌尔禾区","desc_txt":"全球最著名的雅丹地貌风景区"},
        {"name":"世界魔鬼城","tags":"风景,自然","score":4.8,"price":60,"hours":3.0,
         "lat":45.8000,"lng":85.4500,"address":"克拉玛依市乌尔禾区","desc_txt":"雅丹地貌鬼斧神工"},
    ],
    "西宁":[
        {"name":"青海湖","tags":"风景,自然","score":4.9,"price":100,"hours":6.0,
         "lat":36.7800,"lng":100.4900,"address":"海南藏族自治州共和县","desc_txt":"中国最大内陆湖，候鸟天堂"},
        {"name":"茶卡盐湖","tags":"风景,自然","score":4.8,"price":60,"hours":4.0,
         "lat":36.7840,"lng":99.0770,"address":"海西蒙古族藏族自治州乌兰县","desc_txt":"天空之镜，盐湖倒映如镜"},
        {"name":"塔尔寺","tags":"历史,宗教","score":4.8,"price":80,"hours":2.5,
         "lat":36.6360,"lng":101.2300,"address":"西宁市湟中县","desc_txt":"藏传佛教格鲁派六大寺院之一"},
        {"name":"年保玉则","tags":"风景,自然","score":4.9,"price":80,"hours":6.0,
         "lat":33.6500,"lng":101.5700,"address":"果洛藏族自治州久治县","desc_txt":"天神的后花园"},
        {"name":"门源油菜花海","tags":"风景,自然","score":4.8,"price":0,"hours":3.0,
         "lat":37.3780,"lng":101.6140,"address":"海北藏族自治州门源县","desc_txt":"七月金黄油菜花遍布山谷"},
    ],
    "张掖":[
        {"name":"张掖丹霞地貌","tags":"风景,自然","score":4.9,"price":75,"hours":4.0,
         "lat":38.7380,"lng":100.6280,"address":"张掖市临泽县","desc_txt":"中国最美七大丹霞之一"},
        {"name":"马蹄寺","tags":"历史,宗教","score":4.7,"price":41,"hours":2.5,
         "lat":38.3000,"lng":100.8230,"address":"张掖市肃南县","desc_txt":"北魏时期开凿的石窟寺群"},
        {"name":"山丹军马场","tags":"风景,自然","score":4.7,"price":100,"hours":4.0,
         "lat":38.5800,"lng":101.0300,"address":"张掖市山丹县","desc_txt":"世界最大军马场"},
    ],
    "稻城":[
        {"name":"稻城亚丁","tags":"风景,自然","score":5.0,"price":270,"hours":8.0,
         "lat":28.4730,"lng":100.4400,"address":"甘孜藏族自治州稻城县","desc_txt":"最后的香格里拉，三怙主雪山绝美"},
        {"name":"仙乃日神山","tags":"风景,自然","score":4.9,"price":0,"hours":4.0,
         "lat":28.4900,"lng":100.3900,"address":"甘孜藏族自治州稻城县","desc_txt":"三怙主雪山之一"},
        {"name":"洛绒牛场","tags":"风景,自然","score":4.9,"price":0,"hours":4.0,
         "lat":28.4400,"lng":100.4200,"address":"甘孜藏族自治州稻城县","desc_txt":"亚丁最美高山牧场"},
        {"name":"牛奶海","tags":"风景,自然","score":4.9,"price":0,"hours":3.0,
         "lat":28.4200,"lng":100.4400,"address":"甘孜藏族自治州稻城县","desc_txt":"碧蓝如牛奶的高山湖泊"},
        {"name":"五色海","tags":"风景,自然","score":4.9,"price":0,"hours":2.0,
         "lat":28.4100,"lng":100.4500,"address":"甘孜藏族自治州稻城县","desc_txt":"七彩变换的神秘高山湖泊"},
    ],
    # ── 🌍 国际热门城市（海外旅行支持）────────────────────────────────
    "纽约":[
        {"name":"自由女神像","tags":"历史,地标","score":4.9,"price":24,"hours":3.0,
         "lat":40.6892,"lng":-74.0445,"address":"Liberty Island, New York","desc_txt":"美国自由精神的象征，世界著名地标"},
        {"name":"中央公园","tags":"风景,自然","score":4.8,"price":0,"hours":3.0,
         "lat":40.7851,"lng":-73.9683,"address":"Central Park, Manhattan","desc_txt":"纽约城市之肺，843英亩的绿色天堂"},
        {"name":"帝国大厦","tags":"地标,网红","score":4.8,"price":44,"hours":2.0,
         "lat":40.7484,"lng":-73.9856,"address":"350 Fifth Ave, New York","desc_txt":"纽约最具代表性的摩天大楼，102层观景台"},
        {"name":"时代广场","tags":"网红,逛街","score":4.7,"price":0,"hours":2.0,
         "lat":40.7580,"lng":-73.9855,"address":"Times Square, Manhattan","desc_txt":"世界的十字路口，霓虹灯璀璨夺目"},
        {"name":"大都会艺术博物馆","tags":"历史,文化","score":4.9,"price":30,"hours":4.0,
         "lat":40.7794,"lng":-73.9632,"address":"1000 Fifth Ave, New York","desc_txt":"美国最大博物馆，馆藏超300万件艺术品"},
        {"name":"布鲁克林大桥","tags":"地标,风景","score":4.8,"price":0,"hours":1.5,
         "lat":40.7061,"lng":-73.9969,"address":"Brooklyn Bridge, New York","desc_txt":"1883年建成的标志性悬索桥，步行绝佳视角"},
        {"name":"高线公园","tags":"风景,网红","score":4.7,"price":0,"hours":2.0,
         "lat":40.7480,"lng":-74.0048,"address":"High Line Park, Manhattan","desc_txt":"废弃高架铁路改建的空中绿道，艺术装置密布"},
        {"name":"洛克菲勒中心","tags":"地标,网红","score":4.7,"price":40,"hours":2.0,
         "lat":40.7587,"lng":-73.9787,"address":"30 Rockefeller Plaza, New York","desc_txt":"顶层观景台TOP of the Rock俯瞰曼哈顿全貌"},
    ],
    "巴黎":[
        {"name":"埃菲尔铁塔","tags":"地标,历史","score":4.9,"price":28,"hours":3.0,
         "lat":48.8584,"lng":2.2945,"address":"Champ de Mars, Paris","desc_txt":"法国最著名地标，高324米的铁制艺术杰作"},
        {"name":"卢浮宫","tags":"历史,文化","score":4.9,"price":22,"hours":4.0,
         "lat":48.8606,"lng":2.3376,"address":"Rue de Rivoli, Paris","desc_txt":"世界最大博物馆，收藏达芬奇蒙娜丽莎等大师杰作"},
        {"name":"香榭丽舍大道","tags":"逛街,网红","score":4.7,"price":0,"hours":2.0,
         "lat":48.8698,"lng":2.3078,"address":"Champs-Élysées, Paris","desc_txt":"巴黎最著名林荫大道，连接凯旋门与卢浮宫"},
        {"name":"凯旋门","tags":"历史,地标","score":4.8,"price":13,"hours":1.5,
         "lat":48.8738,"lng":2.2950,"address":"Place Charles de Gaulle, Paris","desc_txt":"拿破仑为纪念胜利而建，俯瞰十二条放射大道"},
        {"name":"巴黎圣母院","tags":"历史,宗教","score":4.8,"price":0,"hours":2.0,
         "lat":48.8530,"lng":2.3499,"address":"Île de la Cité, Paris","desc_txt":"哥特式建筑典范，历经850年历史"},
        {"name":"凡尔赛宫","tags":"历史,文化","score":4.9,"price":20,"hours":5.0,
         "lat":48.8049,"lng":2.1204,"address":"Versailles, France","desc_txt":"法国王室宫殿，镜厅辉煌壮观"},
        {"name":"蒙马特艺术区","tags":"历史,网红","score":4.7,"price":0,"hours":3.0,
         "lat":48.8867,"lng":2.3431,"address":"Montmartre, Paris","desc_txt":"艺术家聚集地，圣心大教堂居高临下绝美"},
        {"name":"奥赛博物馆","tags":"历史,文化","score":4.8,"price":16,"hours":3.0,
         "lat":48.8600,"lng":2.3266,"address":"Musée d'Orsay, Paris","desc_txt":"收藏印象派名作，莫奈梵高尽在其中"},
    ],
    "东京":[
        {"name":"浅草寺","tags":"历史,宗教","score":4.8,"price":0,"hours":2.0,
         "lat":35.7148,"lng":139.7967,"address":"Asakusa, Tokyo","desc_txt":"东京最古老寺庙，仲见世购物街风情无限"},
        {"name":"东京塔","tags":"地标,网红","score":4.8,"price":20,"hours":2.0,
         "lat":35.6585,"lng":139.7454,"address":"Minato, Tokyo","desc_txt":"333米高的东京地标，夜景绝美迷人"},
        {"name":"新宿御苑","tags":"风景,自然","score":4.7,"price":5,"hours":3.0,
         "lat":35.6851,"lng":139.7100,"address":"Shinjuku, Tokyo","desc_txt":"春赏樱花秋观红叶的皇家园林"},
        {"name":"涩谷交叉口","tags":"网红,地标","score":4.8,"price":0,"hours":1.5,
         "lat":35.6596,"lng":139.7006,"address":"Shibuya, Tokyo","desc_txt":"世界最繁忙十字路口，超级网红打卡地"},
        {"name":"明治神宫","tags":"历史,宗教","score":4.7,"price":0,"hours":2.0,
         "lat":35.6765,"lng":139.6994,"address":"Yoyogi, Shibuya, Tokyo","desc_txt":"东京最重要的神道神社，森林环绕静谧庄严"},
        {"name":"上野公园","tags":"风景,历史","score":4.7,"price":0,"hours":3.0,
         "lat":35.7148,"lng":139.7731,"address":"Ueno, Tokyo","desc_txt":"博物馆区加赏樱公园，春季最美"},
        {"name":"台场","tags":"网红,风景","score":4.7,"price":0,"hours":3.0,
         "lat":35.6237,"lng":139.7751,"address":"Odaiba, Tokyo","desc_txt":"未来感海湾小岛，远眺彩虹大桥"},
        {"name":"秋叶原","tags":"网红,逛街","score":4.6,"price":0,"hours":2.0,
         "lat":35.6981,"lng":139.7731,"address":"Akihabara, Tokyo","desc_txt":"电子产品与动漫文化圣地"},
    ],
    "济南":[
        {"name":"趵突泉","tags":"风景,自然","score":4.9,"price":40,"hours":2.0,
         "lat":36.6580,"lng":116.9960,"address":"济南市历下区","desc_txt":"天下第一泉，泉城济南的象征，泉水奔涌终年不息"},
        {"name":"大明湖","tags":"风景,历史","score":4.8,"price":30,"hours":2.5,
         "lat":36.6726,"lng":117.0200,"address":"济南市历下区","desc_txt":"济南古城四大名胜之一，湖光山色，历史悠久"},
        {"name":"千佛山","tags":"历史,自然","score":4.7,"price":30,"hours":2.5,
         "lat":36.6343,"lng":117.0442,"address":"济南市历下区","desc_txt":"历城故郡，历山之胜，山中有佛龛千余"},
        {"name":"黑虎泉","tags":"风景,自然","score":4.7,"price":0,"hours":1.5,
         "lat":36.6547,"lng":117.0169,"address":"济南市历下区","desc_txt":"济南七十二名泉之一，三窟并发，水声如虎吼"},
        {"name":"五龙潭","tags":"风景,自然","score":4.6,"price":15,"hours":1.5,
         "lat":36.6618,"lng":116.9906,"address":"济南市市中区","desc_txt":"市区泉水公园，泉眼密集，环境优美清幽"},
        {"name":"辛弃疾纪念祠","tags":"历史,文化","score":4.7,"price":20,"hours":1.5,
         "lat":36.6873,"lng":117.1245,"address":"济南市历城区四风闸","desc_txt":"南宋豪放派词人辛弃疾的故乡纪念地，词史重地"},
        {"name":"泉城广场","tags":"地标,网红","score":4.5,"price":0,"hours":1.0,
         "lat":36.6594,"lng":117.0137,"address":"济南市市中区","desc_txt":"济南最大城市广场，荷花音乐喷泉夜景极美"},
        {"name":"灵岩寺","tags":"历史,宗教","score":4.8,"price":45,"hours":3.0,
         "lat":36.3870,"lng":117.0010,"address":"济南市长清区","desc_txt":"国内四大名刹之一，彩塑罗汉举世无双"},
    ],
    "曲阜":[
        {"name":"孔庙","tags":"历史,文化","score":4.9,"price":90,"hours":3.0,
         "lat":35.5957,"lng":116.9821,"address":"曲阜市","desc_txt":"祭祀孔子的庙宇，世界文化遗产，建筑宏伟壮丽"},
        {"name":"孔府","tags":"历史,文化","score":4.8,"price":60,"hours":2.5,
         "lat":35.5985,"lng":116.9836,"address":"曲阜市","desc_txt":"孔子嫡系后裔居住地，世界文化遗产，规模宏大"},
        {"name":"孔林","tags":"历史,文化","score":4.8,"price":40,"hours":2.5,
         "lat":35.6187,"lng":116.9835,"address":"曲阜市","desc_txt":"孔子家族墓地，古木参天，世界文化遗产"},
        {"name":"尼山圣境","tags":"历史,文化","score":4.7,"price":230,"hours":4.0,
         "lat":35.4830,"lng":117.2290,"address":"曲阜市尼山镇","desc_txt":"孔子诞生地，现代化儒家文化景区，巨型孔子像"},
        {"name":"颜庙","tags":"历史,文化","score":4.6,"price":30,"hours":1.5,
         "lat":35.5979,"lng":116.9756,"address":"曲阜市","desc_txt":"祭祀颜回的庙宇，鲁国文化精粹"},
    ],
    "伦敦":[
        {"name":"大本钟","tags":"地标,历史","score":4.8,"price":0,"hours":1.0,
         "lat":51.5007,"lng":-0.1246,"address":"Westminster, London","desc_txt":"英国标志性哥特式塔楼，与议会大厦相连"},
        {"name":"伦敦眼","tags":"地标,网红","score":4.7,"price":32,"hours":1.5,
         "lat":51.5033,"lng":-0.1195,"address":"South Bank, London","desc_txt":"135米高摩天轮，俯瞰泰晤士河两岸美景"},
        {"name":"大英博物馆","tags":"历史,文化","score":4.9,"price":0,"hours":4.0,
         "lat":51.5194,"lng":-0.1270,"address":"Bloomsbury, London","desc_txt":"世界顶级博物馆，埃及木乃伊罗塞塔石碑"},
        {"name":"伦敦塔桥","tags":"地标,历史","score":4.8,"price":15,"hours":1.5,
         "lat":51.5055,"lng":-0.0754,"address":"Tower Bridge, London","desc_txt":"维多利亚时代哥特式杰作，可开合让船通行"},
        {"name":"白金汉宫","tags":"历史,地标","score":4.7,"price":35,"hours":2.0,
         "lat":51.5014,"lng":-0.1419,"address":"Westminster, London","desc_txt":"英国王室官邸，每日卫兵换岗仪式震撼人心"},
        {"name":"海德公园","tags":"风景,自然","score":4.7,"price":0,"hours":2.0,
         "lat":51.5073,"lng":-0.1657,"address":"Hyde Park, London","desc_txt":"伦敦最大皇家公园，骑马骑车划船皆宜"},
        {"name":"泰特现代艺术馆","tags":"历史,文化","score":4.7,"price":0,"hours":3.0,
         "lat":51.5076,"lng":-0.0994,"address":"South Bank, London","desc_txt":"世界顶级现代艺术馆，工业风建筑别具一格"},
        {"name":"大英博物馆花园","tags":"历史,文化","score":4.6,"price":0,"hours":1.5,
         "lat":51.5188,"lng":-0.1267,"address":"Bloomsbury, London","desc_txt":"博物馆中庭玻璃穹顶下的宁静花园"},
    ],
    "首尔":[
        {"name":"景福宫","tags":"历史,文化","score":4.8,"price":5,"hours":2.5,
         "lat":37.5795,"lng":126.9769,"address":"Jongno-gu, Seoul","desc_txt":"朝鲜王朝正宫，身着韩服可免费入场"},
        {"name":"明洞购物街","tags":"逛街,网红","score":4.6,"price":0,"hours":3.0,
         "lat":37.5635,"lng":126.9831,"address":"Myeongdong, Seoul","desc_txt":"韩国化妆品美食集中地，购物天堂"},
        {"name":"N首尔塔","tags":"地标,网红","score":4.7,"price":16,"hours":2.0,
         "lat":37.5512,"lng":126.9882,"address":"Namsan, Seoul","desc_txt":"首尔制高点480米，情侣锁心愿之塔"},
        {"name":"北村韩屋村","tags":"历史,文化","score":4.7,"price":0,"hours":2.0,
         "lat":37.5824,"lng":126.9850,"address":"Jongno-gu, Seoul","desc_txt":"600年历史传统韩式建筑群，拍照胜地"},
        {"name":"东大门设计广场","tags":"地标,网红","score":4.6,"price":0,"hours":2.0,
         "lat":37.5665,"lng":127.0092,"address":"Jung-gu, Seoul","desc_txt":"扎哈哈迪德设计的未来感地标建筑"},
        {"name":"仁寺洞","tags":"历史,逛街","score":4.6,"price":0,"hours":2.0,
         "lat":37.5740,"lng":126.9850,"address":"Jongno-gu, Seoul","desc_txt":"传统工艺品和韩国文化街区"},
        {"name":"汉江公园","tags":"风景,自然","score":4.6,"price":0,"hours":2.5,
         "lat":37.5278,"lng":126.9914,"address":"Han River, Seoul","desc_txt":"炸鸡啤酒汉江野餐，首尔人最爱休闲地"},
    ],
    "新加坡":[
        {"name":"滨海湾花园","tags":"风景,网红","score":4.9,"price":28,"hours":3.0,
         "lat":1.2816,"lng":103.8636,"address":"Gardens by the Bay, Singapore","desc_txt":"超级树与穹顶温室，夜间灯光秀极为震撼"},
        {"name":"圣淘沙岛","tags":"亲子,游乐","score":4.7,"price":0,"hours":6.0,
         "lat":1.2494,"lng":103.8303,"address":"Sentosa Island, Singapore","desc_txt":"新加坡度假胜地，环球影城缆车沙滩一站式"},
        {"name":"牛车水","tags":"历史,文化","score":4.6,"price":0,"hours":2.0,
         "lat":1.2838,"lng":103.8446,"address":"Chinatown, Singapore","desc_txt":"新加坡华人聚居区，中式庙宇美食云集"},
        {"name":"克拉码头","tags":"美食,网红","score":4.6,"price":0,"hours":2.0,
         "lat":1.2880,"lng":103.8467,"address":"Clarke Quay, Singapore","desc_txt":"新加坡最热闹的夜生活河畔餐饮区"},
        {"name":"滨海湾金沙","tags":"地标,网红","score":4.8,"price":23,"hours":3.0,
         "lat":1.2834,"lng":103.8607,"address":"Marina Bay Sands, Singapore","desc_txt":"世界最贵独立式酒店，无边泳池俯瞰城市"},
        {"name":"国家植物园","tags":"风景,自然","score":4.7,"price":0,"hours":3.0,
         "lat":1.3138,"lng":103.8159,"address":"Botanic Gardens, Singapore","desc_txt":"世界遗产热带植物园，兰花园免费入场"},
        {"name":"小印度","tags":"历史,文化","score":4.5,"price":0,"hours":2.0,
         "lat":1.3063,"lng":103.8502,"address":"Little India, Singapore","desc_txt":"色彩缤纷的印度文化区，香料花环集市"},
    ],
    "迪拜":[
        {"name":"哈利法塔","tags":"地标,网红","score":4.8,"price":37,"hours":2.0,
         "lat":25.1972,"lng":55.2744,"address":"Downtown Dubai","desc_txt":"世界最高建筑828米，124层观景台俯瞰沙漠"},
        {"name":"迪拜购物中心","tags":"逛街,亲子","score":4.7,"price":0,"hours":4.0,
         "lat":25.1975,"lng":55.2796,"address":"Downtown Dubai","desc_txt":"全球最大购物中心，含水族馆溜冰场瀑布"},
        {"name":"棕榈岛","tags":"地标,风景","score":4.8,"price":0,"hours":4.0,
         "lat":25.1124,"lng":55.1390,"address":"Palm Jumeirah, Dubai","desc_txt":"人工岛奇迹，帆船酒店亚特兰蒂斯尽在其中"},
        {"name":"黄金市集","tags":"历史,逛街","score":4.6,"price":0,"hours":2.0,
         "lat":25.2667,"lng":55.2979,"address":"Deira, Dubai","desc_txt":"中东最大黄金珠宝市集，讨价还价乐趣无限"},
        {"name":"迪拜博物馆","tags":"历史,文化","score":4.6,"price":1,"hours":1.5,
         "lat":25.2632,"lng":55.2973,"address":"Al Fahidi, Dubai","desc_txt":"建于1787年古堡，展示迪拜传统游牧生活"},
        {"name":"迪拜滨海","tags":"风景,网红","score":4.7,"price":0,"hours":3.0,
         "lat":25.0818,"lng":55.1347,"address":"Dubai Marina","desc_txt":"超豪华游艇码头，高楼林立运河游船夜景"},
        {"name":"沙漠冒险营地","tags":"风景,自然","score":4.8,"price":80,"hours":6.0,
         "lat":24.8500,"lng":55.5000,"address":"Dubai Desert","desc_txt":"沙漠冲沙骑驼，夜间营地烧烤观星体验"},
    ],
}

# ==========================================
# 🗺️ 城市中心坐标（供OSM API + 天气API使用）
# ==========================================
CITY_CENTER_COORDS = {
    "乌鲁木齐":(43.8256,87.6168),"喀什":(39.4704,75.9895),
    "吐鲁番":(42.9473,89.1895),"喀纳斯":(48.6950,86.9850),
    "伊宁":(43.9085,81.3254),"阿勒泰":(47.8440,88.1220),
    "库车":(41.7195,82.9643),"克拉玛依":(45.5879,84.8892),
    "和田":(37.1155,79.9304),"拉萨":(29.6452,91.1408),
    "日喀则":(29.2680,88.8810),"林芝":(29.6480,94.3620),
    "西宁":(36.6228,101.7782),"张掖":(38.9350,100.4500),
    "嘉峪关":(39.7868,98.2895),"敦煌":(40.1421,94.6614),
    "兰州":(36.0611,103.8344),"成都":(30.5728,104.0668),
    "九寨沟":(33.2600,103.9190),"稻城":(28.4730,100.3050),
    "北京":(39.9042,116.4074),"上海":(31.2304,121.4737),
    "广州":(23.1291,113.2644),"深圳":(22.5431,114.0579),
    "杭州":(30.2741,120.1551),"南京":(32.0603,118.7969),
    "武汉":(30.5928,114.3052),"西安":(34.3416,108.9398),
    "长沙":(28.2278,112.9388),"青岛":(36.0671,120.3826),
    "哈尔滨":(45.8038,126.5349),"厦门":(24.4798,118.0894),
    "三亚":(18.2524,109.5119),"桂林":(25.2736,110.2900),
    "苏州":(31.2989,120.5853),"丽江":(26.8721,100.2338),
    "大理":(25.6066,100.2674),"重庆":(29.5630,106.5516),
    "天津":(39.3434,117.3616),"沈阳":(41.8057,123.4315),
    "大连":(38.9140,121.6147),"香格里拉":(27.8288,99.7068),
    "呼和浩特":(40.8414,111.7519),
    # ── 补充国内城市坐标 ─────────────────────────────────────────────
    "济南":(36.6512,117.1201),"曲阜":(35.5963,116.9916),
    "眉山":(30.0754,103.8480),"江油":(31.7776,104.6440),
    "淄博":(36.8128,118.0559),"泰安":(36.2001,117.0872),
    "烟台":(37.5394,121.3803),"青州":(36.6847,118.4834),
    "南昌":(28.6820,115.8582),"景德镇":(29.2692,117.1783),
    "长春":(43.8171,125.3235),"延吉":(42.9086,129.5131),
    "滁州":(32.3008,118.3170),"合肥":(31.8206,117.2272),
    "温州":(28.0000,120.6720),"宁波":(29.8683,121.5440),
    "绍兴":(30.0300,120.5800),"舟山":(29.9860,122.2070),
    # ── 国际城市坐标 ─────────────────────────────────────────────
    "纽约":(40.7128,-74.0060),"巴黎":(48.8566,2.3522),
    "东京":(35.6762,139.6503),"伦敦":(51.5074,-0.1278),
    "首尔":(37.5665,126.9780),"曼谷":(13.7563,100.5018),
    "新加坡":(1.3521,103.8198),"迪拜":(25.2048,55.2708),
    "悉尼":(-33.8688,151.2093),"罗马":(41.9028,12.4964),
}

# 高德天气城市代码映射（adcode）
CITY_ADCODE = {
    "北京":"110000","上海":"310000","广州":"440100","深圳":"440300",
    "成都":"510100","西安":"610100","杭州":"330100","南京":"320100",
    "武汉":"420100","重庆":"500000","厦门":"350200","苏州":"320500",
    "丽江":"530700","大理":"532900","桂林":"450300","三亚":"460200",
    "青岛":"370200","哈尔滨":"230100","拉萨":"540100","敦煌":"620982",
    "张家界":"430800","黄山":"341000","天津":"120000","昆明":"530100",
    "贵阳":"520100","洛阳":"410300","大连":"210200","沈阳":"210100",
    "兰州":"620100","银川":"640100","乌鲁木齐":"650100","喀什":"653100",
    "吐鲁番":"652100","伊宁":"654002","阿勒泰":"654300","西宁":"630100",
    "张掖":"620700","嘉峪关":"620200","稻城":"513337","九寨沟":"513232",
}

SPOT_PRICE_REF = {
    "故宫博物院":60,"八达岭长城":40,"颐和园":30,"天坛公园":15,"圆明园":25,
    "环球度假区":638,"迪士尼度假区":599,"长隆旅游度假区":350,"长隆海洋王国":395,
    "秦始皇兵马俑":120,"华清宫":120,"大唐芙蓉园":120,
    "大熊猫繁殖研究基地":55,"青城山":80,"都江堰":80,"武侯祠":50,"杜甫草堂":50,
    "武隆天生三桥":125,"大足石刻":115,
    "灵隐寺":75,"宋城":310,"千岛湖":150,"雷峰塔":40,
    "拙政园":70,"虎丘":60,"留园":45,"狮子林":30,"周庄古镇":100,
    "黄鹤楼":70,"归元寺":20,"蜈支洲岛":144,"南山文化旅游区":129,
    "玉龙雪山":100,"泸沽湖":70,"崇圣寺三塔":75,
    "银子岩":65,"龙脊梯田":80,"芦笛岩":90,
    "龙门石窟":90,"老君山":100,"白马寺":35,
    "清明上河园":120,"开封府":65,
    "莫高窟":238,"鸣沙山月牙泉":110,
    "张家界国家森林公园":225,"天门山":278,"玻璃桥":138,"黄龙洞":100,
    "黄山风景区":190,"宏村":104,"西递":104,
    "布达拉宫":200,"大昭寺":85,"纳木错":120,
    "黄果树瀑布":160,"西江千户苗寨":90,
    "世界之窗":220,"欢乐谷":230,"东部华侨城":180,"锦绣中华":200,
    "瘦西湖":100,"个园":45,"何园":45,"泰山":115,
    "峨眉山":160,"乐山大佛":80,"九寨沟风景区":169,
    "西夏王陵":75,"镇北堡西部影城":100,
    "天津之眼":70,"石林":130,"冰雪大世界":328,
    "天山天池":100,"喀纳斯景区":246,"那拉提风景区":120,
    "火焰山":60,"葡萄沟":60,"交河故城":70,"坎儿井乐园":50,
    "高昌故城":70,"赛里木湖":60,"艾提尕尔清真寺":15,
    "卡拉库里湖":50,"库车大峡谷":45,"克孜尔千佛洞":50,
    "珠穆朗玛峰大本营":180,"巴松措":120,"年保玉则":80,
    "稻城亚丁":270,"松赞林寺":115,"虎跳峡":65,
    "黄龙风景区":200,"青海湖":100,"茶卡盐湖":60,"塔尔寺":80,
    "张掖丹霞地貌":75,"嘉峪关关城":120,
}

SPOT_HOURS_REF = {
    "故宫博物院":4.0,"八达岭长城":3.5,"颐和园":3.0,"天坛公园":2.0,"圆明园":2.5,
    "环球度假区":8.0,"迪士尼度假区":8.0,"长隆旅游度假区":6.0,"长隆海洋王国":6.0,
    "秦始皇兵马俑":3.0,"大唐不夜城":2.5,"西安城墙":2.0,"陕西历史博物馆":3.0,
    "大熊猫繁殖研究基地":3.0,"宽窄巷子":1.5,"锦里":1.5,"青城山":5.0,"都江堰":3.0,
    "洪崖洞":1.5,"磁器口古镇":2.0,"武隆天生三桥":4.0,"大足石刻":3.0,
    "西湖":3.0,"灵隐寺":2.0,"宋城":4.0,"千岛湖":6.0,
    "中山陵":2.5,"夫子庙":2.0,"明孝陵":2.0,"南京博物院":3.0,"总统府":2.0,
    "莫高窟":3.0,"鸣沙山月牙泉":3.0,
    "张家界国家森林公园":8.0,"天门山":5.0,
    "黄山风景区":8.0,"泰山":7.0,
    "布达拉宫":3.0,"玉龙雪山":5.0,"泸沽湖":6.0,
    "黄果树瀑布":4.0,"西江千户苗寨":4.0,
    "冰雪大世界":4.0,"九寨沟风景区":8.0,"峨眉山":8.0,
    "漓江":4.0,"龙脊梯田":5.0,"龙门石窟":3.0,
    "天山天池":5.0,"喀纳斯景区":8.0,"喀纳斯湖":5.0,
    "禾木村":4.0,"那拉提风景区":6.0,"火焰山":3.0,
    "葡萄沟":3.0,"交河故城":2.5,"赛里木湖":5.0,
    "帕米尔高原":8.0,"卡拉库里湖":4.0,"稻城亚丁":8.0,
    "黄龙风景区":6.0,"青海湖":6.0,"茶卡盐湖":4.0,
    "珠穆朗玛峰大本营":6.0,"张掖丹霞地貌":4.0,
}

PLACEHOLDER_IMGS = {
    'history': 'https://placehold.co/600x400/FFCCBC/E65100?text=History',
    'park':    'https://placehold.co/600x400/C8E6C9/1B5E20?text=Nature',
    'city':    'https://placehold.co/600x400/B3E5FC/006064?text=City',
    'fun':     'https://placehold.co/600x400/F8BBD0/C2185B?text=Fun',
    'food':    'https://placehold.co/600x400/FFF9C4/F57F17?text=Food',
    'temple':  'https://placehold.co/600x400/D7CCC8/4E342E?text=Temple',
    'mountain':'https://placehold.co/600x400/A5D6A7/1B5E20?text=Mountain',
    'lake':    'https://placehold.co/600x400/81D4FA/01579B?text=Lake',
    'ancient': 'https://placehold.co/600x400/BCAAA4/3E2723?text=Ancient',
    'night':   'https://placehold.co/600x400/7E57C2/FFFFFF?text=Night',
    'desert':  'https://placehold.co/600x400/FFE0B2/E65100?text=Desert',
    'snow':    'https://placehold.co/600x400/E3F2FD/1565C0?text=Snow',
    'prairie': 'https://placehold.co/600x400/DCEDC8/33691E?text=Prairie',
    'canyon':  'https://placehold.co/600x400/EFEBE9/4E342E?text=Canyon',
}

# ==========================================
# 🚫 POI 过滤系统（黑名单+白名单）
# ==========================================
INVALID_POI_KEYWORDS =[
    '停车场','停车库','停车位','停车区','停车楼','地下停车',
    '售票处','出入口','检票口','收费站','高速公路','立交桥','匝道',
    '服务区','休息区','换乘','公交站','地铁站','火车站','高铁站',
    '汽车站','客运站','航站楼','候机楼',
    '酒店','宾馆','旅馆','招待所','民宿管理','连锁酒店','商务酒店',
    '饭店','餐厅','食堂','快餐','外卖','烧烤店','火锅店','奶茶店',
    '咖啡店','便利店','超市','商场','购物中心',
    '汽车服务','汽车销售','汽车修理','汽修厂','4S店','4s店',
    '驾校','洗车行','加油站','充电桩',
    '公厕','卫生间','社区服务','居委会','物业','物业管理',
    '写字楼','办公楼','工业园','厂区','仓库','物流园',
    '批发市场','农贸市场','菜市场',
    '医院','诊所','卫生院','药店','药房',
    '幼儿园','小学','中学','高中','培训','教育',
    '银行','证券','派出所','公安局','政府','街道办',
    '营业厅','移动营业','联通营业','电信营业',
    '有限公司','股份公司','集团有限','企业','工厂','制造',
    '建筑公司','建材','装修','工程有限',
    '门市','门店','专卖店','代理','旗舰店','品牌店',
]

VALID_POI_KEYWORDS =[
    '景区','风景区','国家公园','自然保护区','地质公园','世界遗产',
    '古城','古镇','古街','老街','遗址','故城','博物馆','纪念馆',
    '寺','庙','大昭寺','布达拉宫','清真寺','教堂',
    '山','峰','湖','海','河','瀑布','峡谷','沙漠','草原','冰川','雪山',
    '公园','广场','塔','阁','楼','桥','岛','湾','滩','洞',
    '乐园','度假区','大世界','动物园',
]

def is_valid_poi(name):
    if not name or len(name) < 2 or len(name) > 25:
        return False
    for kw in VALID_POI_KEYWORDS:
        if kw in name:
            return True
    for kw in INVALID_POI_KEYWORDS:
        if kw in name:
            return False
    if re.match(r'^[\d\s\-A-Za-z]+$', name):
        return False
    if re.search(r'(建筑|地标|城之|广场店|中心店|分公司|分店)$', name):
        return False
    return True

def get_smart_image(name):
    if any(k in name for k in['沙漠','沙丘','沙山','戈壁','鸣沙']):
        return PLACEHOLDER_IMGS['desert']
    if any(k in name for k in['冰川','雪山','冰雪','雪峰']):
        return PLACEHOLDER_IMGS['snow']
    if any(k in name for k in ['草原','牧场','草甸']):
        return PLACEHOLDER_IMGS['prairie']
    if any(k in name for k in['峡谷','丹霞','雅丹','大峡谷','魔鬼城']):
        return PLACEHOLDER_IMGS['canyon']
    if any(k in name for k in['博物','故宫','兵马俑','遗址','石窟','碑林','纪念']):
        return PLACEHOLDER_IMGS['history']
    if any(k in name for k in['寺','庙','宫','祠','教堂','清真寺']):
        return PLACEHOLDER_IMGS['temple']
    if any(k in name for k in['山','峰','岭','崖']):
        return PLACEHOLDER_IMGS['mountain']
    if any(k in name for k in['湖','海','河','泉','瀑布','溪','湾','洱海','滇池']):
        return PLACEHOLDER_IMGS['lake']
    if any(k in name for k in['古城','古镇','古街','老街','老门东']):
        return PLACEHOLDER_IMGS['ancient']
    if any(k in name for k in['乐园','欢乐','度假区','游乐','水世界']):
        return PLACEHOLDER_IMGS['fun']
    if any(k in name for k in['夜','外滩','洪崖洞']):
        return PLACEHOLDER_IMGS['night']
    if any(k in name for k in['公园','花园','植物园','湿地','森林']):
        return PLACEHOLDER_IMGS['park']
    return PLACEHOLDER_IMGS['city']

def get_smart_tags(name):
    if any(k in name for k in['沙漠','戈壁','雅丹','丹霞','魔鬼城']):
        return "风景,自然"
    if any(k in name for k in['冰川','雪山','雪峰']):
        return "风景,自然"
    if any(k in name for k in ['草原','牧场','草甸']):
        return "风景,自然"
    if any(k in name for k in['博物','故宫','兵马俑','遗址','石窟','纪念','碑林']):
        return "历史,文化"
    if any(k in name for k in['寺','庙','祠','教堂','清真寺']):
        return "历史,宗教"
    if any(k in name for k in['山','峰','岭','崖','峡谷','雪山']):
        return "风景,爬山"
    if any(k in name for k in['湖','海','河','泉','瀑布','湾','岛']):
        return "风景,自然"
    if any(k in name for k in ['古城','古镇','古街','老街','步行街','巷','坊']):
        return "逛街,文化"
    if any(k in name for k in['乐园','欢乐','度假区','游乐','水世界']):
        return "亲子,游乐"
    if any(k in name for k in ['夜市','美食','小吃']):
        return "美食,逛街"
    if any(k in name for k in ['广场','大桥','塔','索道']):
        return "地标,网红"
    return "风景,推荐"

def get_smart_price(name):
    if name in SPOT_PRICE_REF:
        return SPOT_PRICE_REF[name]
    for ref_name, price in SPOT_PRICE_REF.items():
        if ref_name in name or name in ref_name:
            return price
    if any(k in name for k in['公园','广场','街','路','巷','坊','沙滩','步行街','夜市']):
        return 0
    if any(k in name for k in ['博物馆','纪念馆','纪念堂']):
        return 0
    if any(k in name for k in['草原','牧场','草甸','湿地']):
        return random.choice([0, 50, 80])
    if any(k in name for k in['冰川','雪山']):
        return random.choice([100, 150, 200])
    if any(k in name for k in['沙漠','沙丘','雅丹','丹霞']):
        return random.choice([60, 75, 100])
    if any(k in name for k in['乐园','度假区','水世界']):
        return random.choice([180, 220, 280])
    if any(k in name for k in['山','峰','风景区','峡谷']):
        return random.choice([60, 80, 100])
    return random.choice([0, 30, 50])

def get_smart_hours(name):
    if name in SPOT_HOURS_REF:
        return SPOT_HOURS_REF[name]
    for ref_name, hours in SPOT_HOURS_REF.items():
        if ref_name in name or name in ref_name:
            return hours
    if any(k in name for k in['乐园','度假区','风景区','森林公园','国家公园']):
        return 6.0
    if any(k in name for k in ['草原','牧场']):
        return 5.0
    if any(k in name for k in['冰川','雪山','沙漠','峡谷']):
        return 4.0
    if any(k in name for k in['山','峰']):
        return 4.0
    if any(k in name for k in['湖','海','瀑布']):
        return 3.0
    if any(k in name for k in['博物','纪念馆']):
        return 2.5
    if any(k in name for k in['古城','古镇']):
        return 2.5
    if any(k in name for k in['街','路','巷','坊','夜市']):
        return 1.5
    return 2.0


# ==========================================
# 🌤️ 真实天气API（高德天气接口）
# ==========================================
def fetch_real_weather(city: str) -> str:
    adcode = CITY_ADCODE.get(city)
    if not adcode:
        return _weather_by_season(city)

    cache_key = f"weather_{adcode}"
    with _cache_lock:
        if cache_key in _weather_cache:
            data, ts = _weather_cache[cache_key]
            if time.time() - ts < WEATHER_TTL:
                return data

    try:
        resp = requests.get(
            AMAP_WEATHER_URL,
            params={"key": AMAP_WEB_KEY, "city": adcode, "extensions": "base"},
            timeout=5
        )
        result = resp.json()
        if result.get("status") == "1" and result.get("lives"):
            live = result["lives"][0]
            desc = (f"{live.get('weather','')} "
                    f"{live.get('temperature','')}℃ "
                    f"湿度{live.get('humidity','')}% "
                    f"风向{live.get('winddirection','')} "
                    f"{live.get('windpower','')}级")
            with _cache_lock:
                _weather_cache[cache_key] = (desc, time.time())
            print(f"🌤️ 高德天气[{city}]: {desc}")
            return desc
    except Exception as e:
        print(f"⚠️ 天气API失败 ({city}): {e}")

    fallback = _weather_by_season(city)
    with _cache_lock:
        _weather_cache[cache_key] = (fallback, time.time())
    return fallback

def _weather_by_season(city: str) -> str:
    month = datetime.now().month
    # ── 国际城市天气（四季预测）──────────────────────────────────────
    INTL_WEATHER = {
        "纽约":   (["晴冷 2℃ 冬季，多穿羽绒服"], ["晴暖 18℃ 春季"],["晴热 28℃ 夏季，注意防晒"], ["晴爽 16℃ 秋季"]),
        "巴黎":   (["阴冷 5℃ 冬季，常带伞"], ["多云 14℃ 春季"],["晴暖 25℃ 夏季"], ["凉爽 15℃ 秋季"]),
        "东京":   (["晴冷 8℃ 冬季，清爽"], ["晴暖 18℃ 春季，樱花季"],["晴热 32℃ 夏季，高温高湿"], ["晴爽 20℃ 秋季，红叶季"]),
        "伦敦":   (["阴雨 7℃ 冬季，多带雨伞"],["多云 13℃ 春季，天气多变"], ["晴暖 22℃ 夏季"],["阴雨 13℃ 秋季，防水衣必备"]),
        "首尔":   (["晴冷 -2℃ 冬季，极寒"], ["晴暖 16℃ 春季，樱花盛开"],["晴热 31℃ 夏季，梅雨多"], ["晴爽 20℃ 秋季，枫叶绝美"]),
        "曼谷":   (["晴热 30℃ 凉季，旅游最佳时节"],["晴热 35℃ 热季，极度炎热"],["晴热 32℃ 雨季，多阵雨"], ["晴热 30℃ 凉季"]),
        "新加坡": (["晴热 28℃ 旱季，偶有骤雨"], ["晴热 30℃ 旱季"],["晴热 29℃ 雨季，多下午雷阵雨"],["晴热 28℃ 雨季，注意防晒"]),
        "迪拜":   (["晴暖 22℃ 冬季，旅游最佳时节"], ["晴热 30℃ 春季"],["晴热 43℃ 夏季，极度高温避免户外"], ["晴热 35℃ 秋季"]),
        "悉尼":   (["晴热 26℃ 夏季（南半球）"],["晴暖 20℃ 秋季（南半球）"], ["晴凉 14℃ 冬季（南半球）"],["晴暖 22℃ 春季（南半球）"]),
    }
    if city in INTL_WEATHER:
        seasons = INTL_WEATHER[city]
        idx = 0 if month in[12,1,2] else 1 if month in [3,4,5] else 2 if month in[6,7,8] else 3
        import random as _r
        return _r.choice(seasons[idx])
    # ── 国内城市天气 ──────────────────────────────────────────────────
    if city in['三亚','海口','广州','深圳']:
        return "晴热 32℃ 高温高湿" if 4 <= month <= 10 else "晴暖 25℃ 舒适"
    if city in['哈尔滨','长春','沈阳']:
        return "晴冷 -10℃ 冰雪天气" if month in[12,1,2] else "晴暖 22℃"
    if city in['乌鲁木齐','喀什','吐鲁番']:
        if month in[6,7,8]:
            return "晴热 38℃ 干燥 昼夜温差大"
        elif month in[12,1,2]:
            return "晴冷 -15℃ 干燥"
        return "晴暖 20℃ 昼夜温差大"
    if city in['拉萨','日喀则','西宁']:
        return "晴 15℃ 紫外线强烈 空气稀薄"
    if month in[6,7,8]:
        return "晴 28℃ 夏季"
    elif month in[3,4,5]:
        return "晴 20℃ 春季"
    elif month in[9,10,11]:
        return "晴 18℃ 秋季"
    else:
        return "晴冷 5℃ 冬季"


# ==========================================
# 🧮 协同过滤推荐引擎
# ==========================================
class CollaborativeFilter:
    def __init__(self):
        self.user_item_matrix  = None
        self.item_similarity   = None
        self.last_update       = 0

    def _needs_refresh(self) -> bool:
        return (time.time() - self.last_update) > CF_MATRIX_TTL

    def build_matrix(self):
        if not self._needs_refresh():
            return
        try:
            conn = get_db_connection()
            df   = pd.read_sql(
                "SELECT user_id, spot_id, rating FROM user_ratings WHERE rating > 0",
                conn
            )
            conn.close()
            if df.empty or len(df) < 5:
                print("ℹ️ 评分数据不足，CF模块暂时跳过")
                return

            self.user_item_matrix = df.pivot_table(
                index='user_id', columns='spot_id',
                values='rating', fill_value=0
            )
            item_matrix = self.user_item_matrix.T
            sim         = cosine_similarity(item_matrix)
            self.item_similarity = pd.DataFrame(
                sim,
                index=item_matrix.index,
                columns=item_matrix.index
            )
            self.last_update = time.time()
            print(f"✅ CF矩阵构建完成: {self.user_item_matrix.shape[0]}用户 × "
                  f"{self.user_item_matrix.shape[1]}景点")
        except Exception as e:
            print(f"⚠️ CF矩阵构建失败: {e}")

    def get_cf_scores(self, user_id: int, spot_ids: list) -> dict:
        if self.user_item_matrix is None or self.item_similarity is None:
            return {}
        if user_id not in self.user_item_matrix.index:
            return self._popular_based_scores(spot_ids)

        user_ratings = self.user_item_matrix.loc[user_id]
        rated_spots  = user_ratings[user_ratings > 0].index.tolist()
        if not rated_spots:
            return self._popular_based_scores(spot_ids)

        predictions = {}
        for spot_id in spot_ids:
            if spot_id not in self.item_similarity.index:
                continue
            sims = self.item_similarity.loc[spot_id, rated_spots]
            if sims.sum() == 0:
                continue
            pred = float((sims * user_ratings[rated_spots]).sum() / sims.abs().sum())
            predictions[spot_id] = round(pred, 3)

        return predictions

    def _popular_based_scores(self, spot_ids: list) -> dict:
        if self.user_item_matrix is None:
            return {}
        avg_ratings = self.user_item_matrix.mean(axis=0)
        return {sid: float(avg_ratings.get(sid, 0)) for sid in spot_ids}

    def get_similar_spots(self, spot_id: int, top_k: int = 5) -> list:
        if self.item_similarity is None or spot_id not in self.item_similarity.index:
            return[]
        sims = self.item_similarity[spot_id].drop(spot_id).nlargest(top_k)
        return sims.index.tolist()


cf_engine = CollaborativeFilter()


# ==========================================
# 📊 推荐质量评估系统
# ==========================================
class RecommendationEvaluator:
    @staticmethod
    def precision_at_k(recommended: list, relevant: list, k: int = 5) -> float:
        if not recommended or k <= 0:
            return 0.0
        top_k = recommended[:k]
        hits  = len([r for r in top_k if r in relevant])
        return round(hits / k, 4)

    @staticmethod
    def recall_at_k(recommended: list, relevant: list, k: int = 5) -> float:
        if not relevant or not recommended:
            return 0.0
        top_k = recommended[:k]
        hits  = len([r for r in top_k if r in relevant])
        return round(hits / len(relevant), 4)

    @staticmethod
    def ndcg_at_k(recommended: list, relevant: list, k: int = 5) -> float:
        if not relevant or not recommended:
            return 0.0
        top_k = recommended[:k]
        dcg   = sum(
            (1 / math.log2(i + 2)) for i, r in enumerate(top_k) if r in relevant
        )
        ideal_hits = min(len(relevant), k)
        idcg  = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
        return round(dcg / idcg, 4) if idcg > 0 else 0.0

    @staticmethod
    def intra_list_diversity(recommended_tags: list) -> float:
        if len(recommended_tags) < 2:
            return 1.0
        n = len(recommended_tags)
        total_sim = 0.0
        pairs     = 0
        for i in range(n):
            for j in range(i + 1, n):
                tags_i = set(recommended_tags[i].split(','))
                tags_j = set(recommended_tags[j].split(','))
                if tags_i or tags_j:
                    jaccard = len(tags_i & tags_j) / len(tags_i | tags_j)
                    total_sim += jaccard
                    pairs += 1
        avg_sim = total_sim / pairs if pairs > 0 else 0
        return round(1.0 - avg_sim, 4)

    @staticmethod
    def novelty(recommended_ids: list, spot_popularity: dict) -> float:
        if not recommended_ids:
            return 0.0
        total = 0.0
        for sid in recommended_ids:
            pop = spot_popularity.get(sid, 1)
            total += -math.log2(max(pop / 1000.0, 1e-6))
        return round(total / len(recommended_ids), 4)

    @classmethod
    def evaluate_plan(cls, daily_routes: dict, city: str, tags: str) -> dict:
        all_spots    =[]
        all_tags     =[]
        all_spot_ids =[]

        for day_spots in daily_routes.values():
            for s in day_spots:
                if s.get('type') == 'spot':
                    all_spots.append(s.get('name', ''))
                    all_tags.append(str(s.get('tags', '')))
                    all_spot_ids.append(s.get('id', -1))

        relevant = CLASSIC_SPOTS.get(city, [])
        hits      =[s for s in all_spots if s in relevant]

        try:
            conn = get_db_connection()
            pop_df = pd.read_sql(
                "SELECT spot_id, view_count FROM spot_stats WHERE spot_id IN %s",
                conn, params=(tuple(all_spot_ids) if all_spot_ids else (-1,),)
            )
            conn.close()
            popularity = dict(zip(pop_df['spot_id'], pop_df['view_count']))
        except Exception:
            popularity = {}

        k = min(5, len(all_spots))
        return {
            "precision_at_5":  cls.precision_at_k(all_spots, relevant, k=k),
            "recall_at_5":     cls.recall_at_k(all_spots, relevant, k=k),
            "ndcg_at_5":       cls.ndcg_at_k(all_spots, relevant, k=k),
            "diversity":       cls.intra_list_diversity(all_tags),
            "novelty":         cls.novelty(all_spot_ids, popularity),
            "hit_count":       len(hits),
            "total_spots":     len(all_spots),
        }


evaluator = RecommendationEvaluator()


# ==========================================
# 🔌 数据源1：内置景点数据库
# ==========================================
def seed_builtin_spots_to_db(city):
    if city not in BUILTIN_SPOTS_DB:
        return 0
    spots  = BUILTIN_SPOTS_DB[city]
    conn   = get_db_connection()
    cursor = conn.cursor()
    saved  = 0
    for spot in spots:
        try:
            cursor.execute("SELECT id FROM spots WHERE city=%s AND name=%s",
                           (city, spot['name']))
            if cursor.fetchone():
                continue
            img = get_smart_image(spot['name'])
            cursor.execute("""
                INSERT INTO spots
                (city, name, tags, score, price, hours, lat, lng, address, desc_txt, image_url)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (city, spot['name'], spot['tags'], spot['score'],
                  spot['price'], spot['hours'],
                  spot['lat'], spot['lng'],
                  spot.get('address', city),
                  spot.get('desc_txt', spot['name']), img))
            saved += 1
        except Exception as e:
            print(f"⚠️ 写入 {spot['name']} 失败: {e}")
    conn.commit()
    conn.close()
    print(f"✅ 内置数据库写入 {city}: {saved} 个景点")
    return saved


# ==========================================
# 🔌 数据源2：OpenStreetMap Overpass API
# ==========================================
def fetch_osm_natural_spots(city, radius_km=40):
    """
    ⚠️ 已主动关闭 OpenStreetMap 抓取：
    - 原因：国内访问 overpass-api.de 经常超时，严重拖慢路线规划。
    - 保留函数签名以兼容现有调用，但内部直接快速返回。
    """
    print(f"⏭ 已跳过 OpenStreetMap 抓取 {city}（功能关闭）")
    return 0

def fetch_wikipedia_spot_desc(spot_name: str) -> str:
    try:
        resp = requests.get(WIKIPEDIA_API_URL, params={
            "action": "query", "titles": spot_name,
            "prop": "extracts", "exintro": True, "explaintext": True,
            "format": "json", "exsentences": 2, "redirects": 1,
        }, timeout=8)
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "")
            if extract and len(extract) > 10:
                return re.sub(r'\n+', ' ', extract).strip()[:150]
    except Exception:
        pass
    return ""

def enrich_spots_description_from_wikipedia(city: str):
    try:
        conn = get_db_connection()
        df   = pd.read_sql(
            "SELECT id, name FROM spots WHERE city=%s AND (desc_txt IS NULL OR LENGTH(desc_txt)<10)",
            conn, params=(city,)
        )
        conn.close()
        if df.empty:
            return
        conn   = get_db_connection()
        cursor = conn.cursor()
        for _, row in df.iterrows():
            desc = fetch_wikipedia_spot_desc(row['name'])
            if desc:
                cursor.execute("UPDATE spots SET desc_txt=%s WHERE id=%s", (desc, row['id']))
                time.sleep(0.3)
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️ 维基百科补充失败: {e}")


# ==========================================
# 🔌 数据源4：高德 API
# ==========================================
def process_amap_response(city, url, params, is_classic=False):
    try:
        res  = requests.get(url, params=params, timeout=5)
        data = res.json()
        if data['status'] == '1' and int(data['count']) > 0:
            conn   = get_db_connection()
            cursor = conn.cursor()
            saved  = 0
            for poi in data['pois']:
                name = poi['name']
                if not isinstance(poi.get('location'), str):
                    continue
                if not is_valid_poi(name):
                    continue
                loc      = poi['location'].split(',')
                address  = poi['address'] if isinstance(poi.get('address'), str) else city
                cursor.execute("SELECT id FROM spots WHERE city=%s AND name=%s", (city, name))
                if cursor.fetchone():
                    continue
                image_url = ""
                if poi.get('photos') and poi['photos'][0].get('url'):
                    image_url = poi['photos'][0]['url']
                if not image_url:
                    image_url = get_smart_image(name)
                cursor.execute("""
                    INSERT INTO spots
                    (city, name, tags, score, price, hours, lat, lng, address, desc_txt, image_url)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """, (city, name, get_smart_tags(name),
                      4.9 if is_classic else round(random.uniform(4.0, 4.6), 1),
                      get_smart_price(name), get_smart_hours(name),
                      float(loc[1]), float(loc[0]), address, name, image_url))
                saved += 1
            conn.commit()
            conn.close()
    except Exception as e:
        print(f"❌ 高德数据抓取失败: {e}")

def fetch_specific_poi(city, keyword, is_classic=False):
    url    = "https://restapi.amap.com/v3/place/text"
    params = {'key': AMAP_WEB_KEY, 'keywords': keyword, 'city': city,
              'citylimit': 'true', 'offset': 1, 'page': 1, 'extensions': 'all'}
    process_amap_response(city, url, params, is_classic)

def fetch_and_save_city_data(city):
    # ✅ 修复：海外城市直接跳过Amap全部请求，防止死锁和超时累积
    if is_foreign_city(city):
        print(f"🌐 检测到海外城市[{city}]，跳过高德Amap数据抓取（仅支持国内）")
        return

    print(f"🔍 {city} 景点不足，启动多源融合抓取...")
    seed_builtin_spots_to_db(city)
    if city in CLASSIC_SPOTS:
        for spot_name in CLASSIC_SPOTS[city]:
            fetch_specific_poi(city, spot_name, True)
    fetch_osm_natural_spots(city, radius_km=50)

    url = "https://restapi.amap.com/v3/place/text"

    # ✅ 修复：完善探测请求逻辑 - 只要不是"成功且有数据"就全部退出
    #    原bug：仅判断 status=='1' AND count==0，但高德对无效城市返回status='0'
    #    导致 except pass 后继续执行9次5s请求，最多卡顿45秒
    try:
        probe_params = {
            'key': AMAP_WEB_KEY, 'keywords': '景点',
            'city': city, 'citylimit': 'true', 'offset': 1, 'page': 1
        }
        probe_res = requests.get(url, params=probe_params, timeout=4).json()
        status    = probe_res.get('status', '0')
        count     = int(probe_res.get('count', 0))
        # ✅ 修复：status!='1' 或 count==0 都意味着该城市无数据，直接退出
        if status != '1' or count == 0:
            print(f"⚠️ 高德探测[{city}]：status={status}, count={count}，终止抓取（无效/海外城市）")
            return
        print(f"✅ 高德探测[{city}]：发现 {count} 条景点数据，开始正式抓取...")
    except Exception as e:
        # ✅ 修复：探测请求超时或异常时也要直接退出，不能继续！
        print(f"⚠️ 高德探测请求异常({city})：{e}，跳过全部抓取")
        return

    for kw in['5A级旅游景区', '4A级旅游景区', '风景名胜区', '国家公园',
               '著名寺庙', '历史遗迹', '主题公园', '古镇', '博物馆']:
        params = {
            'key': AMAP_WEB_KEY, 'keywords': kw, 'city': city,
            'citylimit': 'true', 'offset': 15, 'page': 1, 'extensions': 'all'
        }
        process_amap_response(city, url, params)
    threading.Thread(
        target=enrich_spots_description_from_wikipedia,
        args=(city,), daemon=True
    ).start()


# ==========================================
# 🧠 核心算法：TF-IDF + CF + 地理贪心混合推荐
# ==========================================

def get_all_classic_names():
    all_names = set()
    for city_spots in CLASSIC_SPOTS.values():
        for name in city_spots:
            all_names.add(name)
    for city_spots in BUILTIN_SPOTS_DB.values():
        for spot in city_spots:
            all_names.add(spot['name'])
    return all_names

ALL_CLASSIC_NAMES = get_all_classic_names()


def float_to_time(f_hour):
    h = int(f_hour)
    m = int((f_hour - h) * 60)
    if h >= 24: h -= 24
    return f"{h:02d}:{m:02d}"


def generate_tips(name, start_time):
    if any(k in name for k in ['火焰山','库木塔格']):
        return "🌡️ 夏季地表超70℃，务必携带足量矿泉水，避开正午时段！"
    if any(k in name for k in['帕米尔','慕士塔格','珠穆朗玛','喀纳斯','那拉提']):
        return "🏔️ 高海拔地区，注意高原反应，建议携带氧气瓶，徐行缓步。"
    if any(k in name for k in['古城','清真寺','艾提尕尔','香妃墓']):
        return "🕌 参观宗教场所请着装得体，女士建议佩戴头巾，保持安静。"
    if any(k in name for k in['沙漠','鸣沙山','沙丘','戈壁']):
        return "🌵 注意防沙风镜和高倍防晒，黄昏时分景色最美。"
    if any(k in name for k in['冰川','雪山','冰雪','雪峰']):
        return "🧊 注意保暖防晒，冰雪地带穿防滑鞋，遵循向导指引。"
    if any(k in name for k in['草原','牧场','草甸','那拉提','喀拉峻']):
        return "🐴 建议骑马游览，尊重牧民文化，不随意踩踏植被。"
    if "博物" in name or "故宫" in name or "纪念馆" in name:
        return "⚠️ 多数场馆周一闭馆，需提前在官方App预约！"
    if "天安门" in name:
        return "🚩 需提前实名预约，带好身份证，注意安检规定。"
    if any(k in name for k in['长城','泰山','黄山','华山','峨眉山','崂山']):
        return "🥾 山路较陡，穿防滑运动鞋，多补水，量力而行。"
    if any(k in name for k in['寺','庙','大昭寺','灵隐寺','布达拉宫']):
        return "🙏 请保持安静，着装庄重，勿在佛像前拍照。"
    if any(k in name for k in['古城','古镇','老街','街区']):
        return "📸 适合慢逛拍照，注意随身财物安全。"
    if any(k in name for k in['湖','海','江','河','瀑布','洱海','西湖']):
        return "🌊 注意水边安全，不要翻越护栏。"
    if any(k in name for k in['乐园','度假区','欢乐谷','冰雪大世界']):
        return "🎢 建议提前网上购票，工作日出行人少体验更佳。"
    if start_time >= 17.0:
        return "🌆 此时段游览，注意观赏夜景，部分区域需查询开放时间。"
    return "👟 建议穿着舒适运动鞋，带好证件与手机充电宝。"


def get_packing_list(city, tags, weather):
    items =["🪪 身份证", "🔋 充电宝", "🧻 纸巾/湿巾", "💊 常用药品"]
    xinjiang_cities =['乌鲁木齐','喀什','吐鲁番','伊宁','阿勒泰','喀纳斯','库车','克拉玛依','和田']
    if any(c in city for c in xinjiang_cities):
        items +=["🧴 高倍防晒霜SPF50+", "🕶️ 防风沙护目镜", "🌡️ 备用保暖外套(昼夜温差大)"]
        if '吐鲁番' in city:
            items +=["💧 大量矿泉水(火焰山区域)", "🌵 防暑降温药品"]
        if any(c in city for c in['喀纳斯','阿勒泰']):
            items +=["🥾 防水登山鞋", "🎒 轻便防风外套"]
        if '喀什' in city or '和田' in city:
            items +=["🧕 女士头巾(参观清真寺用)"]
    elif any(c in city for c in['拉萨','日喀则','林芝','西宁','稻城','香格里拉']):
        items +=["🧴 高倍防晒霜", "💊 高原反应药(红景天)", "💧 多补水", "🩺 血氧仪"]
    elif any(c in city for c in['三亚','厦门','珠海','海口','大连','青岛']):
        items +=["👙 泳衣/泳裤", "🩴 防滑拖鞋"]
    elif any(c in city for c in['哈尔滨','长春','沈阳','呼和浩特','阿勒泰']):
        items += ["🧣 围巾手套", "🧥 羽绒服", "🔥 暖贴"]
    if "山" in tags or "爬山" in tags:
        items +=["🥾 防滑运动鞋", "🍫 能量棒", "🎒 轻便背包"]
    if "雨" in weather or "阴" in weather:
        items += ["☔ 折叠雨伞"]
    if "晴" in weather:
        items +=["🕶️ 太阳镜", "🧴 防晒霜SPF50+"]
    if "美食" in tags:
        items +=["👜 环保购物袋(装特产)"]
    if "网红" in tags or "拍照" in tags:
        items +=["📷 相机/手机支架"]
    return list(dict.fromkeys(items))


def _get_crowd_level(name, hour) -> str:
    busy_spots =['故宫','长城','西湖','外滩','夫子庙','洪崖洞','鼓浪屿','兵马俑',
                  '大唐不夜城','磁器口','宽窄巷子','布达拉宫','喀什古城','喀纳斯']
    is_busy   = any(s in name for s in busy_spots)
    peak_hour = (9.0 <= hour <= 11.0) or (14.0 <= hour <= 16.0)
    if is_busy and peak_hour:
        return "🔴 较拥挤"
    if is_busy:
        return "🟡 适中"
    return "🟢 舒适"


def record_spot_view(spot_id: int):
    def _update():
        try:
            conn   = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO spot_stats (spot_id, view_count)
                VALUES (%s, 1)
                ON DUPLICATE KEY UPDATE view_count = view_count + 1
            """, (spot_id,))
            conn.commit()
            conn.close()
        except Exception:
            pass
    threading.Thread(target=_update, daemon=True).start()


def plan_multiday_route(city, tags, days, start_loc=None, must_visit="",
                        weather_info="", user_id=None, budget_pref="normal",
                        budget_total=0, people=1):
    # ✅ 修复：海外城市早期快速返回，避免触发后续Amap/OSM等全套抓取
    if is_foreign_city(city):
        print(f"🌐 检测到海外城市[{city}]，本系统仅支持国内城市，快速返回空结果")
        return {}, "", 0,[]

    conn = get_db_connection()

    must_visit_list =[x.strip() for x in must_visit.replace('，', ',').split(',') if x.strip()]
    if must_visit_list:
        for spot_name in must_visit_list:
            check = pd.read_sql("SELECT id FROM spots WHERE city LIKE %s AND name LIKE %s",
                                conn, params=(f"%{city}%", f"%{spot_name}%"))
            if check.empty:
                fetch_specific_poi(city, spot_name, True)

    sql = "SELECT * FROM spots WHERE city LIKE %s"
    df  = pd.read_sql(sql, conn, params=(f"%{city}%",))

    if len(df) < days * 4:
        conn.close()
        fetch_and_save_city_data(city)
        conn = get_db_connection()
        df   = pd.read_sql(sql, conn, params=(f"%{city}%",))

    conn.close()
    if df.empty:
        return {}, "", 0,[]

    df['corpus'] = df['tags'] + " " + df['name']
    tfidf = TfidfVectorizer()
    try:
        tfidf_matrix   = tfidf.fit_transform(df['corpus'])
        user_vec       = tfidf.transform([tags.replace(',', ' ')])
        df['ml_score'] = cosine_similarity(user_vec, tfidf_matrix).flatten()
    except Exception:
        df['ml_score'] = 0

    cf_scores = {}
    if user_id:
        cf_engine.build_matrix()
        spot_ids  = df['id'].tolist()
        cf_scores = cf_engine.get_cf_scores(user_id, spot_ids)
        print(f"🤝 CF scores for user {user_id}: {len(cf_scores)} 条预测")

    is_raining = "雨" in weather_info

    _per_ppd = (budget_total / max(int(people), 1) / max(int(days), 1)) if budget_total > 0 else 9999
    _is_ultra_low = (budget_pref == 'ultra_low') or (_per_ppd <= 60 and budget_total > 0)

    if _is_ultra_low:
        free_df = df[df['price'] == 0].copy()
        if len(free_df) >= max(days * 2, 4):
            df = free_df
            print(f"🔒 极限预算(¥{_per_ppd:.0f}/人/天)：硬过滤至 {len(df)} 个完全免费景点")
        elif len(free_df) > 0:
            df = df[df['price'] <= 10].copy()
            print(f"⚠️ 免费景点不足({len(free_df)}个)，扩展至≤¥10，共 {len(df)} 个")
        else:
            df = df.nsmallest(max(days * 3, 10), 'price').copy()
            print(f"⚠️ 无免费景点数据，取最便宜 {len(df)} 个景点")
    elif budget_pref == 'low' and budget_total > 0:
        cheap_df = df[df['price'] <= 50].copy()
        if len(cheap_df) >= max(days * 2, 4):
            df = cheap_df
            print(f"💸 穷游模式：硬过滤至≤¥50景点，共 {len(df)} 个")

    _ticket_budget_per_day = 0.0
    if budget_total > 0:
        _ticket_budget_per_day = budget_total * 0.20 / max(int(people), 1) / max(int(days), 1)
        print(f"💡 门票日预算上限: ¥{_ticket_budget_per_day:.1f}/人/天 "
              f"(总预算¥{budget_total} × 20% / {people}人 / {days}天)")

    def calculate_final_score(row):
        tfidf_s   = row['score'] * 10 + row['ml_score'] * 15
        cf_s      = cf_scores.get(row['id'], 0) * 10
        classic_s = 0
        if city in CLASSIC_SPOTS and row['name'] in CLASSIC_SPOTS[city]:
            classic_s = 200
        elif row['name'] in ALL_CLASSIC_NAMES:
            classic_s = 100

        score = tfidf_s * 0.5 + cf_s * 0.3 + classic_s * 0.2

        if row['score'] >= 4.8:
            score += 30
            
        is_must = False
        if must_visit_list:
            for m in must_visit_list:
                if m in row['name'] or row['name'] in m:
                    is_must = True
                    break
        if is_must:
            score += 20000  

        if is_raining and any(k in row['name'] for k in ['博物', '馆', '室内']):
            score += 40
        if '自然' in str(row['tags']) and '自然' in tags:
            score += 50

        if budget_pref == 'ultra_low' or _is_ultra_low:
            if row['price'] == 0:
                score += 500   
            else:
                score -= row['price'] * 50  
        elif budget_pref == 'low':
            if row['price'] == 0:
                score += 200   
            elif row['price'] <= 30:
                score += 50
            else:
                score -= row['price'] * 10  
        elif budget_pref == 'normal':
            if row['price'] == 0:
                score += 30
            elif row['price'] > 300:
                score -= 80
            elif row['price'] > 200:
                score -= 50
            elif row['price'] > 100:
                score -= 20    

        if _ticket_budget_per_day > 0 and row['price'] > _ticket_budget_per_day:
            excess = row['price'] - _ticket_budget_per_day
            budget_penalty = excess * 8
            score -= budget_penalty

        return score

    df['final_score'] = df.apply(calculate_final_score, axis=1)
    candidates = df.sort_values(by='final_score', ascending=False).to_dict(orient='records')

    daily_routes         = {}
    unvisited            = candidates.copy()
    global_visited_names =[]
    total_ticket_price   = 0

    print(f"🗺️ 规划 {city} {days} 天路线 (用户:{user_id}, 预算偏好:{budget_pref}, 总预算:¥{budget_total})")
    print(f"📊 候选TOP5: {[c['name'] for c in candidates[:5]]}")

    for day in range(1, days + 1):
        day_route    =[]
        current_time = 9.0
        has_lunch    = False

        valid_unvisited =[s for s in unvisited if s['name'] not in global_visited_names]
        
        # 🚀 修复：如果当前天数没有可用景点，从所有候选中重新选择（避免某些天为空）
        if not valid_unvisited:
            # 从原始候选中选择未访问过的景点
            valid_unvisited = [s for s in candidates if s['name'] not in global_visited_names]
            if not valid_unvisited:
                # 如果仍然没有，则跳过这一天
                print(f"⚠️ Day {day}: 无可用景点，跳过")
                daily_routes[day] = []
                continue
        
        unvisited = valid_unvisited

        # 🚀 起点选择逻辑：强化「知名/地标」优先级，避免第一天从小众景点开始
        if start_loc:
            best_idx = 0
            best_val = -float('inf')
            for i, spot in enumerate(unvisited):
                dist = geodesic(start_loc, (spot['lat'], spot['lng'])).km
                base_score = spot['final_score']

                # 经典&内置地标获得显式加分，第一天加权更高
                classic_bonus = 0
                if city in CLASSIC_SPOTS and spot['name'] in CLASSIC_SPOTS[city]:
                    classic_bonus += 400
                elif spot['name'] in ALL_CLASSIC_NAMES:
                    classic_bonus += 200
                if day == 1:
                    classic_bonus *= 1.5

                # 距离惩罚适当降低，防止「离酒店近但不知名」的景点压过城市地标
                dist_penalty = dist * (3.0 if day == 1 else 4.0)

                val = base_score + classic_bonus - dist_penalty
                if val > best_val:
                    best_val = val
                    best_idx = i
            seed_spot = unvisited.pop(best_idx)
        else:
            # 无起点坐标时，直接选择综合评分最高的景点作为当日起点
            unvisited.sort(key=lambda s: s['final_score'], reverse=True)
            seed_spot = unvisited.pop(0)

        if "天安门" in seed_spot['name']:
            current_time = 5.5

        seed_spot['time_slot'] = (f"{float_to_time(current_time)} - "
                                   f"{float_to_time(current_time + seed_spot['hours'])}")
        seed_spot['tips']   = generate_tips(seed_spot['name'], current_time)
        seed_spot['reason'] = ("✨ 必去地标" if seed_spot['final_score'] > 100
                               else "📍 热门推荐")
        seed_spot['type']   = 'spot'
        seed_spot['crowd']  = _get_crowd_level(seed_spot['name'], current_time)
        record_spot_view(seed_spot['id'])

        day_route.append(seed_spot)
        global_visited_names.append(seed_spot['name'])
        total_ticket_price += seed_spot['price']
        curr_loc     = (seed_spot['lat'], seed_spot['lng'])
        current_time += seed_spot['hours'] + 0.5

        while current_time < 20.0 and len(day_route) < 6:
            if 11.5 <= current_time <= 13.0 and not has_lunch:
                day_route.append({
                    "id": -1, "name": "地道午餐", "type": "dining",
                    "price": 0, "hours": 1.0, "lat": curr_loc[0], "lng": curr_loc[1],
                    "image_url": PLACEHOLDER_IMGS['food'],
                    "time_slot": f"{float_to_time(current_time)} - {float_to_time(current_time+1.0)}",
                    "tips": "🍜 就近寻找当地特色小馆，比景区内餐饮实惠3倍！",
                    "tags": "美食", "final_score": 0, "score": 5.0,
                    "reason": "补充体力", "crowd": "🟢 舒适"
                })
                current_time += 1.0
                has_lunch     = True
                continue

            valid_candidates =[]
            for spot in unvisited:
                if spot['name'] in global_visited_names:
                    continue
                    
                is_must = False
                if must_visit_list:
                    for m in must_visit_list:
                        if m in spot['name'] or spot['name'] in m:
                            is_must = True
                            break
                            
                dist = geodesic(curr_loc, (spot['lat'], spot['lng'])).km
                max_dist = (80.0 if city in['喀什','吐鲁番','伊宁','阿勒泰','喀纳斯',
                                              '日喀则','林芝','稻城','阿坝', '北京'] else 30.0)
                
                # 🚀 修复：必去景点无视距离限制
                if dist > max_dist and not is_must:
                    continue
                # 🚀 修复：必去景点无视闭馆时间限制（强行排进去）
                if current_time > 15.5 and any(k in spot['name'] for k in['博物','故宫','纪念馆']) and not is_must:
                    continue
                    
                valid_candidates.append((spot, dist, is_must))

            if not valid_candidates:
                break

            for item in valid_candidates:
                spot, dist, is_must = item
                pick_score = spot['final_score']

                # 经典/地标景点在整条线路中都获得更高优先级
                classic_bonus = 0
                if city in CLASSIC_SPOTS and spot['name'] in CLASSIC_SPOTS[city]:
                    classic_bonus += 300
                elif spot['name'] in ALL_CLASSIC_NAMES:
                    classic_bonus += 150
                # 越靠前的天数，对知名景点权重越高
                classic_bonus *= (1.3 if day == 1 else 1.0)

                # 距离惩罚：降低权重，允许为打卡地标多走一点路
                pick_score += classic_bonus - dist * 3.5

                # 🚀 修复：必去景点在寻路时获得绝对优先权
                if is_must:
                    pick_score += 50000 

                if _is_ultra_low or budget_pref == 'ultra_low':
                    pick_score -= spot['price'] * 50.0  
                elif budget_pref == 'low':
                    pick_score -= spot['price'] * 10.0
                elif _ticket_budget_per_day > 0 and spot['price'] > _ticket_budget_per_day:
                    pick_score -= (spot['price'] - _ticket_budget_per_day) * 6

                spot['_pick_score'] = pick_score

            valid_candidates.sort(key=lambda x: x[0]['_pick_score'], reverse=True)
            next_spot = valid_candidates[0][0]

            real_idx = next((i for i, s in enumerate(unvisited) if s['id'] == next_spot['id']), -1)
            if real_idx != -1:
                unvisited.pop(real_idx)
            end_time = current_time + next_spot['hours']
            next_spot['time_slot'] = f"{float_to_time(current_time)} - {float_to_time(end_time)}"
            next_spot['tips']   = generate_tips(next_spot['name'], current_time)
            next_spot['reason'] = "🚶‍♂️ 顺路推荐"
            next_spot['type']   = 'spot'
            next_spot['crowd']  = _get_crowd_level(next_spot['name'], current_time)
            record_spot_view(next_spot['id'])

            day_route.append(next_spot)
            global_visited_names.append(next_spot['name'])
            total_ticket_price += next_spot['price']
            curr_loc     = (next_spot['lat'], next_spot['lng'])
            current_time = end_time + 0.5

        # 🚀 修复：如果当天没有景点，尝试从候选中补充至少1个
        if not day_route or not any(s.get('type') == 'spot' for s in day_route):
            added = False
            # 优先从未访问的候选中选择
            for spot in candidates:
                if spot['name'] not in global_visited_names:
                    spot_copy = spot.copy()
                    spot_copy['time_slot'] = f"{float_to_time(9.0)} - {float_to_time(9.0 + spot_copy['hours'])}"
                    spot_copy['tips'] = generate_tips(spot_copy['name'], 9.0)
                    spot_copy['reason'] = "📍 推荐景点"
                    spot_copy['type'] = 'spot'
                    spot_copy['crowd'] = _get_crowd_level(spot_copy['name'], 9.0)
                    day_route.append(spot_copy)
                    global_visited_names.append(spot_copy['name'])
                    total_ticket_price += spot_copy['price']
                    print(f"✅ Day {day}: 补充景点 {spot_copy['name']}")
                    added = True
                    break
            
            # 如果没有未访问的候选，则从所有候选中选择（允许重复）
            if not added and candidates:
                spot = candidates[day % len(candidates)]  # 循环选择
                spot_copy = spot.copy()
                spot_copy['time_slot'] = f"{float_to_time(9.0)} - {float_to_time(9.0 + spot_copy['hours'])}"
                spot_copy['tips'] = generate_tips(spot_copy['name'], 9.0)
                spot_copy['reason'] = "📍 热门景点"
                spot_copy['type'] = 'spot'
                spot_copy['crowd'] = _get_crowd_level(spot_copy['name'], 9.0)
                day_route.append(spot_copy)
                total_ticket_price += spot_copy['price']
                print(f"✅ Day {day}: 补充热门景点 {spot_copy['name']}")
        
        daily_routes[day] = day_route

    # 🚀 关键修复：确保所有天都有数据
    # 如果某些天没有数据，从候选中补充
    for day in range(1, days + 1):
        if day not in daily_routes or not daily_routes[day]:
            print(f"⚠️ Day {day} 数据缺失，从候选中补充...")
            day_route = []
            for spot in candidates:
                if spot['name'] not in global_visited_names:
                    spot_copy = spot.copy()
                    spot_copy['time_slot'] = f"{float_to_time(9.0)} - {float_to_time(9.0 + spot_copy['hours'])}"
                    spot_copy['tips'] = generate_tips(spot_copy['name'], 9.0)
                    spot_copy['reason'] = "📍 推荐景点"
                    spot_copy['type'] = 'spot'
                    spot_copy['crowd'] = _get_crowd_level(spot_copy['name'], 9.0)
                    day_route.append(spot_copy)
                    global_visited_names.append(spot_copy['name'])
                    total_ticket_price += spot_copy['price']
                    print(f"✅ Day {day}: 补充景点 {spot_copy['name']}")
                    break
            
            if not day_route and candidates:
                spot = candidates[day % len(candidates)]
                spot_copy = spot.copy()
                spot_copy['time_slot'] = f"{float_to_time(9.0)} - {float_to_time(9.0 + spot_copy['hours'])}"
                spot_copy['tips'] = generate_tips(spot_copy['name'], 9.0)
                spot_copy['reason'] = "📍 热门景点"
                spot_copy['type'] = 'spot'
                spot_copy['crowd'] = _get_crowd_level(spot_copy['name'], 9.0)
                day_route.append(spot_copy)
                total_ticket_price += spot_copy['price']
                print(f"✅ Day {day}: 补充热门景点 {spot_copy['name']}")
            
            daily_routes[day] = day_route
    
    has_spots = any(
        any(s.get('type') == 'spot' for s in spots)
        for spots in daily_routes.values()
    )
    if not has_spots:
        print(f"⚠️ [{city}] 路线规划结果为空，跳过LLM寄语生成，直接返回。")
        return {}, "", 0,[]

    enhanced_tags = f"{tags} (当前预算模式: {budget_pref})"

    # 🚀 使用单独线程为旅游寄语增加「硬超时」保护，防止LLM异常阻塞整个请求
    ai_comment = ""
    try:
        def _gen_comment():
            return llm_service.generate_trip_analysis(city, days, enhanced_tags, daily_routes, weather_info)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_gen_comment)
            max_wait = min(LLM_GUIDE_HARD_TIMEOUT, LLM_GUIDE_TIMEOUT)
            ai_comment = future.result(timeout=max_wait)
    except concurrent.futures.TimeoutError:
        print(f"⚠️ 旅游寄语生成超过硬超时 {LLM_GUIDE_HARD_TIMEOUT}s，已放弃等待，继续返回路线。")
        ai_comment = ""
    except Exception as e:
        print(f"⚠️ 旅游寄语生成异常: {e}")
        ai_comment = ""

    return daily_routes, ai_comment, total_ticket_price, global_visited_names


# ==========================================
# 🚀 API 路由区域
# ==========================================

@app.route('/api/register', methods=['POST'])
def api_register():
    try:
        data     = request.json
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()
        nickname = data.get('nickname', username)
        email    = data.get('email', '')

        if not username or not password:
            return jsonify({"code": 400, "msg": "用户名和密码不能为空"})
        if len(username) < 2 or len(username) > 20:
            return jsonify({"code": 400, "msg": "用户名长度2-20位"})
        if len(password) < 6:
            return jsonify({"code": 400, "msg": "密码至少6位"})

        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE username=%s", (username,))
        if cursor.fetchone():
            conn.close()
            return jsonify({"code": 409, "msg": "用户名已存在"})

        hashed = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, password_hash, nickname, email) VALUES (%s,%s,%s,%s)",
            (username, hashed, nickname, email)
        )
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()

        token = generate_token(user_id, username)
        print(f"✅ 新用户注册: {username} (id={user_id})")
        return jsonify({
            "code": 200, "msg": "注册成功",
            "token": token,
            "user": {"id": user_id, "username": username, "nickname": nickname}
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": f"注册失败: {str(e)}"})


@app.route('/api/login', methods=['POST'])
def api_login():
    try:
        data     = request.json
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()

        if not username or not password:
            return jsonify({"code": 400, "msg": "请输入用户名和密码"})

        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, password_hash, nickname, email FROM users WHERE username=%s",
            (username,)
        )
        row = cursor.fetchone()
        conn.close()

        if not row:
            return jsonify({"code": 401, "msg": "用户名不存在"})
        user_id, pw_hash, nickname, email = row

        if not verify_password(password, pw_hash):
            return jsonify({"code": 401, "msg": "密码错误"})

        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET last_login=NOW() WHERE id=%s", (user_id,))
        conn.commit()
        conn.close()

        token = generate_token(user_id, username)
        print(f"✅ 用户登录: {username} (id={user_id})")
        return jsonify({
            "code": 200, "msg": "登录成功",
            "token": token,
            "user": {"id": user_id, "username": username, "nickname": nickname, "email": email}
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": f"登录失败: {str(e)}"})


@app.route('/api/user/profile', methods=['GET'])
@jwt_required
def api_user_profile():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, username, nickname, email, created_at, last_login FROM users WHERE id=%s",
            (g.user_id,)
        )
        row = cursor.fetchone()
        conn.close()
        if not row:
            return jsonify({"code": 404, "msg": "用户不存在"})
        uid, uname, nick, email, created, last_login = row

        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM trip_history WHERE user_id=%s", (uid,))
        trip_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM user_ratings WHERE user_id=%s", (uid,))
        rating_count = cursor.fetchone()[0]
        conn.close()

        return jsonify({
            "code": 200,
            "data": {
                "id": uid, "username": uname, "nickname": nick, "email": email,
                "created_at": str(created), "last_login": str(last_login),
                "trip_count": trip_count, "rating_count": rating_count,
            }
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/plan', methods=['POST'])
@optional_jwt
def api_plan():
    try:
        t0 = time.time()
        data   = request.json
        
        days_raw = data.get('days')
        days = int(days_raw) if days_raw is not None else 3

        people_raw = data.get('people')
        people = int(people_raw) if people_raw is not None else 1
        
        city   = data.get('city', '').replace('市', '').strip()
        tags   = data.get('tags', '')
        must_visit   = data.get('must_visit', '')
        start_loc    = data.get('hotel_loc', None) or data.get('user_loc', None)
        budget_pref  = data.get('budget_pref', 'normal')
        budget_total = int(data.get('budget_total', 0) or 0)
        user_id      = getattr(g, 'user_id', None)

        # 🚀 修复：海外城市立即拦截，防止高德API死锁和无限加载
        if is_foreign_city(city):
            print(f"🚫 检测到海外城市: {city}，立即拦截")
            return jsonify({
                "code": 422,
                "msg": (f"❌ 本系统暂不支持海外城市「{city}」。"
                        f"系统仅覆盖中国大陆旅游数据（含新疆、西藏、内蒙古等），"
                        f"请输入国内城市，例如：北京、成都、西安、乌鲁木齐、拉萨等。")
            })

        if budget_total > 0:
            server_pref = _calc_budget_pref(budget_total, people, days)
            pref_rank   = {'ultra_low': 0, 'low': 1, 'normal': 2, 'high': 3}
            if pref_rank.get(server_pref, 2) < pref_rank.get(budget_pref, 2):
                print(f"🔧 服务端修正: budget_pref {budget_pref} → {server_pref} "
                      f"(¥{budget_total}/{people}人/{days}天 = ¥{budget_total/people/days:.0f}/人/天)")
                budget_pref = server_pref

        # 基本健壮性保护：防止异常大输入导致计算量爆炸
        if days <= 0:
            days = 1
        elif days > 15:
            print(f"⚠️ days 超出合理范围({days})，自动截断为15天")
            days = 15
        if people <= 0:
            people = 1
        elif people > 20:
            print(f"⚠️ people 超出合理范围({people})，自动截断为20人")
            people = 20

        print(f"📡 规划请求: city={city}, days={days}, people={people}, "
              f"budget_pref={budget_pref}, budget_total={budget_total}, user={user_id}")

        # ── 并行获取天气（不阻塞主流程）────────────────────────────────────
        provided_weather = data.get('weather', '')
        if provided_weather:
            weather_info = provided_weather
        else:
            # 在后台线程中获取天气，与后续DB初始化并行执行
            _weather_future = concurrent.futures.ThreadPoolExecutor(max_workers=1).submit(
                fetch_real_weather, city
            )

        cache_key    = _route_cache_key(city, tags, days, must_visit, budget_pref)
        cached_result = get_cached_route(cache_key) if not user_id else None

        # 等待天气结果（此时DB可能已在plan_multiday_route中并行访问）
        if not provided_weather:
            try:
                weather_info = _weather_future.result(timeout=8)
            except Exception:
                weather_info = ""

        if cached_result:
            print(f"⚡ 命中缓存，直接返回！")
            routes, comment, ticket_cost = cached_result
            spot_names =[]
        else:
            routes, comment, ticket_cost, spot_names = plan_multiday_route(
                city, tags, days, start_loc, must_visit, weather_info, user_id,
                budget_pref, budget_total=budget_total, people=people)
            if routes and not user_id:
                set_cached_route(cache_key, (routes, comment, ticket_cost))

        if not routes:
            return jsonify({
                "code": 400,
                "msg": f"未找到 '{city}' 的足够景点数据，请尝试输入具体旅游城市名称。"
            })

        packing     = get_packing_list(city, tags, weather_info)
        budget_ai   = SmartBudgetAI(city, days, people, budget_pref, budget_total)
        full_budget = budget_ai.calculate_total(ticket_cost)

        per_ppd = budget_total / people / days if budget_total > 0 else 0
        budget_warning = None
        suggested_min  = round(people * days * 150)  
        if per_ppd > 0 and per_ppd <= 60:
            budget_warning = {
                "level":   "danger",
                "icon":    "🚨",
                "title":   "预算极度不足",
                "message": (f"¥{budget_total}÷{people}人÷{days}天 = ¥{per_ppd:.0f}/人/天，"
                            f"这个预算连住宿成本都难以覆盖。已为您规划全免费景点路线。"
                            f"若想相对舒适地游览{city}，建议至少准备 ¥{suggested_min} 元（¥150/人/天）。"
                            f"海景房通常¥300-800/晚，海鲜大餐¥100-300/人，均远超当前预算。"),
            }
        elif per_ppd > 60 and per_ppd <= 120:
            budget_warning = {
                "level":   "warn",
                "icon":    "⚠️",
                "title":   "预算较为紧张",
                "message": (f"¥{per_ppd:.0f}/人/天属于紧张型旅行，已优先推荐低价/免费景点。"
                            f"建议住青旅或经济型酒店，自带零食，避开景区餐饮。"
                            f"如需更舒适的体验，建议增加至 ¥{suggested_min} 元。"),
            }

        total_spots = sum(len([s for s in day_spots if s.get('type') == 'spot'])
                         for day_spots in routes.values())
        free_spots  = sum(len([s for s in day_spots if s.get('type') == 'spot'
                                and s.get('price', 0) == 0])
                         for day_spots in routes.values())
        summary = {
            "total_days":  len(routes),
            "total_spots": total_spots,
            "free_spots":  free_spots,
            "paid_spots":  total_spots - free_spots,
        }

        eval_metrics = evaluator.evaluate_plan(routes, city, tags)

        plan_id = None
        if user_id and routes:
            plan_id = _save_trip_history(
                user_id, city, days, people, tags, budget_total,
                routes, comment, full_budget
            )

        elapsed = (time.time() - t0) * 1000
        print(f"✅ 规划完成[{city} {days}天]，总耗时 {elapsed:.0f} ms")
        return jsonify({
            "code":           200,
            "data":           routes,
            "packing_list":   packing,
            "comment":        comment,
            "budget":         full_budget,
            "summary":        summary,
            "weather":        weather_info,
            "eval_metrics":   eval_metrics,
            "plan_id":        plan_id,
            "personalized":   user_id is not None,
            "budget_warning": budget_warning,   
        })
    except Exception as e:
        print(f"❌ 服务器错误: {e}")
        traceback.print_exc()
        return jsonify({"code": 500, "msg": f"服务器内部错误: {str(e)}"})


def _save_trip_history(user_id, city, days, people, tags, budget_total,
                        routes, comment, full_budget) -> int | None:
    try:
        spot_names =[]
        for day_spots in routes.values():
            for s in day_spots:
                if s.get('type') == 'spot':
                    spot_names.append(s['name'])

        route_json = json.dumps(routes, ensure_ascii=False)
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO trip_history
            (user_id, city, days, people, tags, budget_total, route_json,
             ai_comment, total_budget, spot_names, created_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW())
        """, (user_id, city, days, people, tags, budget_total,
              route_json, comment,
              full_budget.get('total', 0),
              ','.join(spot_names[:10])))
        conn.commit()
        plan_id = cursor.lastrowid
        conn.close()
        print(f"💾 行程已保存: plan_id={plan_id}")
        return plan_id
    except Exception as e:
        print(f"⚠️ 行程保存失败: {e}")
        return None


@app.route('/api/trip/history', methods=['GET'])
@jwt_required
def api_trip_history():
    try:
        page  = int(request.args.get('page', 1))
        limit = int(request.args.get('limit', 10))
        offset = (page - 1) * limit

        conn = get_db_connection()
        df   = pd.read_sql("""
            SELECT id, city, days, people, tags, budget_total, total_budget,
                   spot_names, ai_comment, is_favorite, created_at
            FROM trip_history
            WHERE user_id=%s
            ORDER BY created_at DESC
            LIMIT %s OFFSET %s
        """, conn, params=(g.user_id, limit, offset))

        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM trip_history WHERE user_id=%s", (g.user_id,))
        total = cursor.fetchone()[0]
        conn.close()

        return jsonify({
            "code": 200,
            "data": df.to_dict(orient='records'),
            "total": total,
            "page": page,
            "limit": limit,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/trip/detail/<int:plan_id>', methods=['GET'])
@jwt_required
def api_trip_detail(plan_id):
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, city, days, people, tags, budget_total, total_budget,
                   route_json, ai_comment, is_favorite, created_at
            FROM trip_history
            WHERE id=%s AND user_id=%s
        """, (plan_id, g.user_id))
        row = cursor.fetchone()
        conn.close()
        if not row:
            return jsonify({"code": 404, "msg": "行程不存在或无权访问"})

        (pid, city, days, people, tags, budget_total, total_budget,
         route_json, ai_comment, is_fav, created_at) = row

        return jsonify({
            "code": 200,
            "data": {
                "id": pid, "city": city, "days": days, "people": people,
                "tags": tags, "budget_total": budget_total,
                "total_budget": total_budget,
                "route": json.loads(route_json) if route_json else {},
                "ai_comment": ai_comment,
                "is_favorite": bool(is_fav),
                "created_at": str(created_at),
            }
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/trip/favorite', methods=['POST'])
@jwt_required
def api_trip_favorite():
    try:
        data    = request.json
        plan_id = data.get('plan_id')
        conn    = get_db_connection()
        cursor  = conn.cursor()
        cursor.execute(
            "SELECT is_favorite FROM trip_history WHERE id=%s AND user_id=%s",
            (plan_id, g.user_id)
        )
        row = cursor.fetchone()
        if not row:
            conn.close()
            return jsonify({"code": 404, "msg": "行程不存在"})
        new_fav = not bool(row[0])
        cursor.execute(
            "UPDATE trip_history SET is_favorite=%s WHERE id=%s",
            (new_fav, plan_id)
        )
        conn.commit()
        conn.close()
        return jsonify({
            "code": 200,
            "msg": "已收藏" if new_fav else "已取消收藏",
            "is_favorite": new_fav
        })
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/trip/delete/<int:plan_id>', methods=['DELETE'])
@jwt_required
def api_trip_delete(plan_id):
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM trip_history WHERE id=%s AND user_id=%s",
            (plan_id, g.user_id)
        )
        affected = cursor.rowcount
        conn.commit()
        conn.close()
        if affected == 0:
            return jsonify({"code": 404, "msg": "行程不存在或无权删除"})
        return jsonify({"code": 200, "msg": "已删除"})
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/spot/rate', methods=['POST'])
@jwt_required
def api_spot_rate():
    try:
        data    = request.json
        spot_id = int(data.get('spot_id'))
        rating  = float(data.get('rating', 0))
        comment = data.get('comment', '')

        if not (1 <= rating <= 5):
            return jsonify({"code": 400, "msg": "评分须在1-5之间"})

        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM spots WHERE id=%s", (spot_id,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            return jsonify({"code": 404, "msg": "景点不存在"})
        spot_name = row[0]

        cursor.execute("""
            INSERT INTO user_ratings (user_id, spot_id, rating, comment, rated_at)
            VALUES (%s, %s, %s, %s, NOW())
            ON DUPLICATE KEY UPDATE
              rating=VALUES(rating), comment=VALUES(comment), rated_at=NOW()
        """, (g.user_id, spot_id, rating, comment))

        cursor.execute("""
            UPDATE spots
            SET score = (
                SELECT AVG(rating) FROM user_ratings WHERE spot_id=%s
            )
            WHERE id=%s
        """, (spot_id, spot_id))

        conn.commit()
        conn.close()

        threading.Thread(target=cf_engine.build_matrix, daemon=True).start()

        print(f"⭐ 用户{g.user_id} 对 [{spot_name}] 评分: {rating}")
        return jsonify({
            "code": 200,
            "msg": f"感谢您对「{spot_name}」的{rating}星评价！",
            "spot_name": spot_name,
            "rating": rating,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/spot/ratings/<int:spot_id>', methods=['GET'])
def api_spot_ratings(spot_id):
    try:
        conn = get_db_connection()
        df   = pd.read_sql("""
            SELECT ur.user_id, u.nickname, ur.rating, ur.comment, ur.rated_at
            FROM user_ratings ur
            JOIN users u ON ur.user_id = u.id
            WHERE ur.spot_id=%s
            ORDER BY ur.rated_at DESC
            LIMIT 20
        """, conn, params=(spot_id,))

        cursor = conn.cursor()
        cursor.execute("SELECT AVG(rating), COUNT(*) FROM user_ratings WHERE spot_id=%s",
                       (spot_id,))
        row       = cursor.fetchone()
        avg_rating = round(float(row[0]), 2) if row[0] else 0
        count      = int(row[1])
        conn.close()

        return jsonify({
            "code": 200,
            "spot_id": spot_id,
            "avg_rating": avg_rating,
            "rating_count": count,
            "ratings": df.to_dict(orient='records'),
        })
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/user/ratings', methods=['GET'])
@jwt_required
def api_user_ratings():
    try:
        conn = get_db_connection()
        df   = pd.read_sql("""
            SELECT ur.spot_id, s.name as spot_name, s.city, ur.rating,
                   ur.comment, ur.rated_at
            FROM user_ratings ur
            JOIN spots s ON ur.spot_id = s.id
            WHERE ur.user_id=%s
            ORDER BY ur.rated_at DESC
        """, conn, params=(g.user_id,))
        conn.close()
        return jsonify({"code": 200, "data": df.to_dict(orient='records')})
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/swap', methods=['POST'])
@optional_jwt
def api_swap():
    try:
        data          = request.json
        city          = data.get('city', '').replace('市', '').strip()
        lat           = float(data.get('lat'))
        lng           = float(data.get('lng'))
        tags          = data.get('tags', '')
        exclude_names = data.get('exclude_names',[])
        user_id       = getattr(g, 'user_id', None)

        conn = get_db_connection()
        sql  = "SELECT * FROM spots WHERE city LIKE %s"
        df   = pd.read_sql(sql, conn, params=(f"%{city}%",))
        conn.close()

        if df.empty:
            return jsonify({"code": 404, "msg": "该城市暂无更多备选景点"})

        df = df[~df['name'].isin(exclude_names)]
        if df.empty:
            return jsonify({"code": 404, "msg": "没有更多不重复的景点了"})

        cf_scores = {}
        if user_id:
            cf_engine.build_matrix()
            cf_scores = cf_engine.get_cf_scores(user_id, df['id'].tolist())

        def calc_swap_score(row):
            dist         = geodesic((lat, lng), (row['lat'], row['lng'])).km
            base_score   = row['score'] * 10
            tag_bonus    = 15 if any(t in str(row['tags']) for t in tags.split(',')) else 0
            classic_bonus = 50 if row['name'] in ALL_CLASSIC_NAMES else 0
            cf_bonus     = cf_scores.get(row['id'], 0) * 8
            return base_score + tag_bonus + classic_bonus + cf_bonus - (dist * 3)

        df['swap_score'] = df.apply(calc_swap_score, axis=1)
        best_spot        = df.sort_values(by='swap_score', ascending=False).iloc[0].to_dict()

        best_spot['tips']   = generate_tips(best_spot['name'], 14.0)
        best_spot['reason'] = "🔄 智能平替"
        best_spot['type']   = 'spot'
        best_spot['crowd']  = _get_crowd_level(best_spot['name'], 14.0)
        record_spot_view(best_spot['id'])

        return jsonify({"code": 200, "data": best_spot})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": f"替换失败: {str(e)}"})


@app.route('/api/spot/similar/<int:spot_id>', methods=['GET'])
def api_similar_spots(spot_id):
    try:
        cf_engine.build_matrix()
        similar_ids = cf_engine.get_similar_spots(spot_id, top_k=6)

        if not similar_ids:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT tags, city FROM spots WHERE id=%s", (spot_id,))
            row = cursor.fetchone()
            conn.close()
            if row:
                tags_str, city = row
                conn = get_db_connection()
                df   = pd.read_sql("""
                    SELECT id, name, city, tags, score, price, image_url
                    FROM spots
                    WHERE tags LIKE %s AND id != %s
                    ORDER BY score DESC LIMIT 6
                """, conn, params=(f"%{tags_str.split(',')[0]}%", spot_id))
                conn.close()
                return jsonify({"code": 200, "source": "content_based",
                                "data": df.to_dict(orient='records')})
            return jsonify({"code": 200, "source": "none", "data":[]})

        conn = get_db_connection()
        df   = pd.read_sql(
            f"SELECT id, name, city, tags, score, price, image_url FROM spots "
            f"WHERE id IN ({','.join(str(i) for i in similar_ids)})",
            conn
        )
        conn.close()
        return jsonify({
            "code": 200,
            "source": "collaborative_filter",
            "data": df.to_dict(orient='records')
        })
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/ai/spot_desc', methods=['POST'])
def api_ai_spot_desc():
    """AI景点深度解说接口（用户点击换一换/查看景点时调用）"""
    try:
        data      = request.json
        spot_name = data.get('spot_name', '').strip()
        city      = data.get('city', '').strip()
        tags      = data.get('tags', '')
        if not spot_name or not city:
            return jsonify({"code": 400, "msg": "spot_name和city不能为空"})
        desc = llm_service.generate_spot_description(spot_name, city, tags)
        if not desc:
            # 回退到数据库描述
            conn = get_db_connection()
            df   = pd.read_sql(
                "SELECT desc_txt FROM spots WHERE city LIKE %s AND name LIKE %s LIMIT 1",
                conn, params=(f"%{city}%", f"%{spot_name}%")
            )
            conn.close()
            desc = df.iloc[0]['desc_txt'] if not df.empty else f"欢迎游览{spot_name}！"
        return jsonify({"code": 200, "spot_name": spot_name, "description": desc})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/ai/daily_highlight', methods=['POST'])
def api_ai_daily_highlight():
    """AI生成单天行程亮点slogan"""
    try:
        data       = request.json
        city       = data.get('city', '').strip()
        day        = int(data.get('day', 1))
        spot_names = data.get('spot_names',[])
        if not city or not spot_names:
            return jsonify({"code": 400, "msg": "参数不足"})
        slogan = llm_service.generate_daily_highlight(city, day, spot_names)
        return jsonify({"code": 200, "day": day, "slogan": slogan or f"Day{day} 精彩探索"})
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/parse_intent', methods=['POST'])
def api_parse_intent():
    try:
        data = request.json
        text = data.get('text', '')
        if not text:
            return jsonify({"code": 400, "msg": "输入不能为空"})
        parsed_data = llm_service.parse_user_intent(text)
        if parsed_data:
            if not parsed_data.get('city'):
                return jsonify({
                    "code": 422,
                    "msg":  "未能识别出目标城市，请明确提及，例如：「去乌鲁木齐玩3天」",
                    "data": parsed_data
                })
            city = parsed_data.get('city', '')
            # 🚀 修复：LLM解析出海外城市时，直接返回422，不调用任何API
            if is_foreign_city(city):
                print(f"🚫 LLM解析出海外城市: {city}，返回422")
                return jsonify({
                    "code": 422,
                    "msg":  (f"❌ 本系统暂不支持海外城市「{city}」，"
                             f"请输入中国大陆城市，例如：北京、成都、西安、乌鲁木齐等。"),
                    "data": parsed_data
                })
            weather_info = fetch_real_weather(city)
            parsed_data['weather'] = weather_info
            return jsonify({"code": 200, "data": parsed_data})
        else:
            return jsonify({"code": 500, "msg": "解析失败，请手动填写表单"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": f"系统内部错误: {str(e)}"})


@app.route('/api/hot_spots', methods=['GET'])
def api_hot_spots():
    city  = request.args.get('city', '')
    limit = int(request.args.get('limit', 10))

    cache_key = f"hot_{city}_{limit}"
    with _cache_lock:
        if cache_key in _hot_spots_cache:
            data, ts = _hot_spots_cache[cache_key]
            if time.time() - ts < HOT_SPOTS_TTL:
                return jsonify({"code": 200, "data": data})

    try:
        conn = get_db_connection()
        city_condition = "AND s.city LIKE %s" if city else ""
        params = (f"%{city}%", limit) if city else (limit,)
        df = pd.read_sql(f"""
            SELECT s.id, s.name, s.city, s.tags, s.score, s.price,
                   s.image_url, COALESCE(ss.view_count, 0) as view_count,
                   COALESCE(ss.rating_count, 0) as rating_count
            FROM spots s
            LEFT JOIN spot_stats ss ON s.id = ss.spot_id
            WHERE 1=1 {city_condition}
            ORDER BY (s.score * 10 + COALESCE(ss.view_count, 0) * 0.01) DESC
            LIMIT %s
        """, conn, params=params)
        conn.close()

        data = df.to_dict(orient='records')
        with _cache_lock:
            _hot_spots_cache[cache_key] = (data, time.time())

        return jsonify({"code": 200, "data": data})
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/weather', methods=['GET'])
def api_weather():
    city = request.args.get('city', '').strip()
    if not city:
        return jsonify({"code": 400, "msg": "city参数不能为空"})
    weather = fetch_real_weather(city)
    return jsonify({"code": 200, "city": city, "weather": weather})


@app.route('/api/eval/metrics', methods=['POST'])
def api_eval_metrics():
    try:
        data         = request.json
        recommended  = data.get('recommended',[])
        relevant     = data.get('relevant',[])
        tags_list    = data.get('tags_list',[])
        spot_ids     = data.get('spot_ids',[])
        k            = int(data.get('k', 5))

        popularity = {}
        if spot_ids:
            try:
                conn   = get_db_connection()
                pop_df = pd.read_sql(
                    f"SELECT spot_id, view_count FROM spot_stats "
                    f"WHERE spot_id IN ({','.join(str(i) for i in spot_ids)})",
                    conn
                )
                conn.close()
                popularity = dict(zip(pop_df['spot_id'], pop_df['view_count']))
            except Exception:
                pass

        metrics = {
            "precision_at_k": RecommendationEvaluator.precision_at_k(recommended, relevant, k),
            "recall_at_k":    RecommendationEvaluator.recall_at_k(recommended, relevant, k),
            "ndcg_at_k":      RecommendationEvaluator.ndcg_at_k(recommended, relevant, k),
            "diversity":      RecommendationEvaluator.intra_list_diversity(tags_list),
            "novelty":        RecommendationEvaluator.novelty(spot_ids, popularity),
            "k":              k,
            "recommended_count": len(recommended),
            "relevant_count":    len(relevant),
        }
        return jsonify({"code": 200, "metrics": metrics})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/eval/ab_compare', methods=['POST'])
def api_eval_ab_compare():
    try:
        data    = request.json
        city    = data.get('city', '')
        tags    = data.get('tags', '风景')
        days    = int(data.get('days', 3))
        user_id = data.get('user_id')

        routes_a, _, _, _ = plan_multiday_route(city, tags, days, user_id=None)
        spots_a =[s['name'] for d in routes_a.values() for s in d if s.get('type')=='spot']
        tags_a  =[str(s.get('tags','')) for d in routes_a.values()
                   for s in d if s.get('type')=='spot']

        routes_b, _, _, _ = plan_multiday_route(city, tags, days, user_id=user_id)
        spots_b =[s['name'] for d in routes_b.values() for s in d if s.get('type')=='spot']
        tags_b  =[str(s.get('tags','')) for d in routes_b.values()
                   for s in d if s.get('type')=='spot']

        relevant = CLASSIC_SPOTS.get(city,[])
        k        = min(5, len(spots_a), len(spots_b))

        result = {
            "method_a": {
                "name":        "纯TF-IDF内容过滤",
                "precision":   RecommendationEvaluator.precision_at_k(spots_a, relevant, k),
                "recall":      RecommendationEvaluator.recall_at_k(spots_a, relevant, k),
                "ndcg":        RecommendationEvaluator.ndcg_at_k(spots_a, relevant, k),
                "diversity":   RecommendationEvaluator.intra_list_diversity(tags_a),
                "spots":       spots_a,
            },
            "method_b": {
                "name":        "TF-IDF + 协同过滤混合推荐",
                "precision":   RecommendationEvaluator.precision_at_k(spots_b, relevant, k),
                "recall":      RecommendationEvaluator.recall_at_k(spots_b, relevant, k),
                "ndcg":        RecommendationEvaluator.ndcg_at_k(spots_b, relevant, k),
                "diversity":   RecommendationEvaluator.intra_list_diversity(tags_b),
                "spots":       spots_b,
            },
            "k": k, "city": city,
        }
        return jsonify({"code": 200, "data": result})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/admin/stats', methods=['GET'])
def api_admin_stats():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM users")
        user_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM trip_history")
        trip_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM user_ratings")
        rating_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM spots")
        spot_count = cursor.fetchone()[0]

        hot_cities_df = pd.read_sql("""
            SELECT city, COUNT(*) as plan_count
            FROM trip_history
            GROUP BY city
            ORDER BY plan_count DESC
            LIMIT 10
        """, conn)

        rating_dist_df = pd.read_sql("""
            SELECT FLOOR(rating) as star, COUNT(*) as count
            FROM user_ratings
            GROUP BY FLOOR(rating)
            ORDER BY star
        """, conn)

        trend_df = pd.read_sql("""
            SELECT DATE(created_at) as date, COUNT(*) as count
            FROM trip_history
            WHERE created_at >= DATE_SUB(NOW(), INTERVAL 7 DAY)
            GROUP BY DATE(created_at)
            ORDER BY date
        """, conn)

        hot_spots_df = pd.read_sql("""
            SELECT s.name, s.city, ss.view_count, s.score
            FROM spots s
            JOIN spot_stats ss ON s.id = ss.spot_id
            ORDER BY ss.view_count DESC
            LIMIT 10
        """, conn)

        tag_df = pd.read_sql("""
            SELECT tags, COUNT(*) as count
            FROM trip_history
            GROUP BY tags
            ORDER BY count DESC
            LIMIT 8
        """, conn)

        conn.close()

        return jsonify({
            "code": 200,
            "data": {
                "overview": {
                    "user_count":   user_count,
                    "trip_count":   trip_count,
                    "rating_count": rating_count,
                    "spot_count":   spot_count,
                },
                "hot_cities":     hot_cities_df.to_dict(orient='records'),
                "rating_dist":    rating_dist_df.to_dict(orient='records'),
                "trip_trend":     trend_df.to_dict(orient='records'),
                "hot_spots":      hot_spots_df.to_dict(orient='records'),
                "tag_preference": tag_df.to_dict(orient='records'),
            }
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/cities', methods=['GET'])
def api_cities():
    keyword   = request.args.get('q', '').strip()
    all_cities = list(CLASSIC_SPOTS.keys())
    for c in BUILTIN_SPOTS_DB.keys():
        if c not in all_cities:
            all_cities.append(c)
    if keyword:
        matched =[c for c in all_cities if keyword in c]
    else:
        matched = all_cities
    return jsonify({"code": 200, "data": matched})


@app.route('/api/cache/clear', methods=['POST'])
def api_clear_cache():
    with _cache_lock:
        _route_cache.clear()
        _hot_spots_cache.clear()
    return jsonify({"code": 200, "msg": "路线缓存已清除"})


@app.route('/api/seed_city', methods=['POST'])
def api_seed_city():
    try:
        data  = request.json
        city  = data.get('city', '').replace('市', '').strip()
        if not city:
            return jsonify({"code": 400, "msg": "city参数不能为空"})
        count = seed_builtin_spots_to_db(city)
        osm   = fetch_osm_natural_spots(city, radius_km=50)
        return jsonify({
            "code": 200,
            "msg": f"城市[{city}]数据预填充完成",
            "builtin_count": count, "osm_count": osm,
        })
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/spots/list', methods=['GET'])
def api_spots_list():
    city = request.args.get('city', '').strip()
    if not city:
        return jsonify({"code": 400, "msg": "city参数不能为空"})
    try:
        conn = get_db_connection()
        df   = pd.read_sql(
            "SELECT id, name, tags, score, price FROM spots WHERE city LIKE %s ORDER BY score DESC",
            conn, params=(f"%{city}%",)
        )
        conn.close()
        return jsonify({"code": 200, "city": city,
                        "count": len(df), "spots": df.to_dict(orient='records')})
    except Exception as e:
        return jsonify({"code": 500, "msg": str(e)})


@app.route('/api/cf/rebuild', methods=['POST'])
def api_cf_rebuild():
    cf_engine.last_update = 0
    cf_engine.build_matrix()
    has_matrix = cf_engine.user_item_matrix is not None
    shape      = (cf_engine.user_item_matrix.shape
                  if has_matrix else (0, 0))
    return jsonify({
        "code": 200,
        "msg":  "CF矩阵已重建",
        "users":  shape[0],
        "items":  shape[1],
    })


@app.route('/api/health', methods=['GET'])
def api_health():
    try:
        conn   = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        db_ok = False
    return jsonify({
        "code": 200,
        "status": "healthy" if db_ok else "degraded",
        "db": "connected" if db_ok else "disconnected",
        "llm": "ready" if llm_service.client else "unavailable",
        "cf_matrix": cf_engine.user_item_matrix is not None,
        "jwt": JWT_AVAILABLE,
        "bcrypt": BCRYPT_AVAILABLE,
        "timestamp": datetime.now().isoformat(),
    })


if __name__ == '__main__':
    # Windows 下在项目根目录推荐使用以下命令启动虚拟环境中的 Flask：
    # .\.venv\Scripts\python.exe app.py
    # （上面只是启动示例，本文件本身仍由 Python 解释器直接执行）

    # ── 初始化连接池 ──────────────────────────────────────────────────────
    _db_pool = _SimpleDBPool(DB_CONFIG, pool_size=8)
    print(f"✅ MySQL连接池初始化（pool_size=8）")

    print("=" * 60)
    print("🎓 Qwen3 AI 旅游推荐系统（毕业设计版）启动！")
    print(f"   模型: {LLM_MODEL} @ {LLM_BASE_URL}")
    print(f"   数据库: {DB_CONFIG['host']}/{DB_CONFIG['db']}")
    print(f"   JWT: {'✅ PyJWT' if JWT_AVAILABLE else '⚠️ 降级模式'}")
    print(f"   密码: {'✅ bcrypt' if BCRYPT_AVAILABLE else '⚠️ SHA256'}")
    print(f"   内置城市数: {len(BUILTIN_SPOTS_DB)} (含{len([c for c in BUILTIN_SPOTS_DB if c in['纽约','巴黎','东京','伦敦','首尔','曼谷','新加坡','迪拜']])}个国际城市)")
    print(f"   LLM意图解析: timeout={LLM_INTENT_TIMEOUT}s / max_tokens={LLM_INTENT_MAX_TOKENS} / ctx={LLM_INTENT_NUM_CTX}")
    print(f"   LLM旅游寄语: timeout={LLM_GUIDE_TIMEOUT}s / max_tokens={LLM_GUIDE_MAX_TOKENS} / ctx={LLM_GUIDE_NUM_CTX}")
    print(f"   LLM景点解说: timeout={LLM_SPOT_TIMEOUT}s / max_tokens={LLM_SPOT_MAX_TOKENS}")
    print(f"   GPU配置: num_gpu={LLM_NUM_GPU} (‑1=全GPU，0=纯CPU)")
    print(f"   意图缓存: ✅ 开启（TTL=1h，相同query 0ms响应）")
    print(f"   连接池: ✅ MySQL pool_size=8，并行天气获取: ✅")
    print("=" * 60)
    print("📌 接口列表：")
    print("   POST /api/register          用户注册")
    print("   POST /api/login             用户登录")
    print("   GET  /api/user/profile      用户信息（需JWT）")
    print("   GET  /api/trip/history      行程历史（需JWT）")
    print("   GET  /api/trip/detail/:id   行程详情（需JWT）")
    print("   POST /api/trip/favorite     收藏/取消收藏（需JWT）")
    print("   POST /api/spot/rate         景点评分（需JWT）")
    print("   GET  /api/spot/ratings/:id  景点评分列表")
    print("   GET  /api/spot/similar/:id  相似景点（CF算法）")
    print("   GET  /api/hot_spots         热门景点排行")
    print("   GET  /api/weather           实时天气")
    print("   POST /api/eval/metrics      推荐质量评估")
    print("   POST /api/eval/ab_compare   A/B对比实验")
    print("   GET  /api/admin/stats       管理后台统计")
    print("   GET  /api/health            系统健康检查")
    print("   POST /api/ai/spot_desc      AI景点深度解说 ★新增")
    print("   POST /api/ai/daily_highlight AI每日亮点slogan ★新增")
    print("=" * 60)
    print("🔧 本版本修复与优化内容：")
    print("   ① 【UI修复】景点卡片高度自适应，文字自动换行，彻底解决截断问题")
    print("   ② 【AI增强】移除 /no_think 限制，释放 Qwen3 8B 深度推理与写作能力")
    print("   ③ 【AI增强】重构 System Prompt，让模型扮演金牌导游，输出更生动")
    print("   ④ 【AI增强】大幅提升 max_tokens 和 num_ctx，支持生成 800+ 字长文")
    print("   ⑤ 【UI增强】重写 AI 景点解说弹窗，增加毛玻璃效果与优雅排版")
    print("=" * 60)
    print("💡 Ollama性能调优建议（在命令行运行）：")
    print("   OLLAMA_NUM_PARALLEL=1 ollama serve  # 单并发，避免GPU资源争抢")
    print("   OLLAMA_FLASH_ATTENTION=1 ollama serve  # 开启Flash Attention，速度+30%")
    print("   # 或设置环境变量后重启Ollama服务")
    print("=" * 60)

    threading.Thread(target=cf_engine.build_matrix, daemon=True).start()
    # 使用多线程模式，避免一个慢请求（如某次LLM调用）阻塞所有后续请求
    app.run(debug=True, port=5000, threaded=True)