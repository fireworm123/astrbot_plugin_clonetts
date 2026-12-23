import base64
import json
import re
import uuid

import aiohttp

from astrbot.api import logger

from ..utils.mp3_base64_to_wav_base64 import mp3_base64_to_wav_base64
# python version: ==3.11

# 检测日语平假名、片假名与半角片假名（不含中/日通用标点）
JAPANESE_KANA_RE = re.compile(r"[\u3041-\u3096\u30A1-\u30FA\uFF66-\uFF9D]")
V2_RESOURCE_IDS = {"seed-icl-2.0", "seed-tts-2.0"}


def contains_japanese_kana(text: str) -> bool:
    """判断文本中是否包含日语假名。"""
    return bool(text and JAPANESE_KANA_RE.search(text))


def resolve_explicit_language(
    plugin, text: str, explicit_language: str | None = None
) -> str | None:
    """根据显式参数、配置模式与文本内容解析火山引擎 explicit_language 取值。"""
    candidate = (explicit_language or "").strip().lower()
    if not candidate or candidate == "auto":
        mode = str(getattr(plugin, "language_mode", "auto") or "auto").strip().lower()
        if mode == "none":
            return None
        if mode == "auto":
            return "ja" if contains_japanese_kana(text) else "zh-cn"
        return mode

    if candidate == "none":
        return None
    return candidate


def resolve_speaker_and_resource(
    plugin, resolved_lang: str | None
) -> tuple[str, str]:
    """根据目标语种选择对应的音色 ID 与 X-Api-Resource-Id。"""
    voice_type = str(getattr(plugin, "voice_type", "") or "").strip()
    ja_voice_type = str(getattr(plugin, "ja_voice_type", "") or "").strip()

    if resolved_lang == "ja" and ja_voice_type:
        speaker = ja_voice_type
    else:
        speaker = voice_type or ja_voice_type

    configured_resource = str(getattr(plugin, "resource_id", "auto") or "auto").strip()
    if not configured_resource or configured_resource == "auto":
        resource_id = "seed-icl-2.0" if speaker.startswith("S_") else "seed-tts-2.0"
    else:
        resource_id = configured_resource

    return speaker, resource_id


async def tts_http_stream(
    self, text, context_texts=None, explicit_language: str | None = None
):
    resolved_lang = resolve_explicit_language(self, text, explicit_language)
    speaker, resource_id = resolve_speaker_and_resource(self, resolved_lang)
    if not speaker:
        logger.error("CloneTTS 未配置可用的音色 ID（voice_type / ja_voice_type），跳过合成")
        return None

    is_v2_resource = resource_id in V2_RESOURCE_IDS
    headers = {
        "X-Api-Key": self.api_key,  # 新版控制台 API Key
        "X-Api-Resource-Id": resource_id,  # 按音色类型/配置自动路由资源 ID
        "X-Api-Request-Id": str(uuid.uuid4()),  # 标识客户端请求ID
        "Content-Type": "application/json",
        "Connection": "keep-alive",
    }
    ctx_list = []
    if context_texts:
        if isinstance(context_texts, str):
            ctx_list = [context_texts]
        elif isinstance(context_texts, list):
            ctx_list = context_texts
        else:
            logger.warning(
                f"Invalid context_texts type: {type(context_texts)}, expected str or list."
            )

    additions_payload = {
        "disable_markdown_filter": True,
        "enable_latex_tn": True,
    }
    if resolved_lang:
        additions_payload["explicit_language"] = resolved_lang
    # 官方文档：context_texts 仅适用于 2.0 音色与声音复刻 2.0 表现力增强版
    if ctx_list and is_v2_resource:
        additions_payload["context_texts"] = ctx_list
    additions_json_str = json.dumps(additions_payload, ensure_ascii=False)

    req_params = {
        "text": text,
        "speaker": speaker,
        "audio_params": {
            "format": "mp3",
            "sample_rate": self.sample_rate,
            "enable_timestamp": True,
            "speech_rate": self.speed_ratio,
            "loudness_rate": self.loudness_rate,
        },
        "additions": additions_json_str,
    }
    # 官方文档：req_params.model 仅针对声音复刻 2.0 生效
    if resource_id == "seed-icl-2.0":
        req_params["model"] = "seed-tts-2.0-expressive"  # standard 版不支持语音指令 context_texts

    params = {
        "user": {
            "uid": f"{uuid.uuid4()}",
        },
        "req_params": req_params,
    }
    logger.debug(
        f"CloneTTS 请求参数: resource_id={resource_id}, speaker={speaker}, explicit_language={resolved_lang}"
    )

    async with aiohttp.ClientSession() as session:
        url = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
        try:
            async with session.post(url, headers=headers, json=params) as response:
                if response.status != 200:
                    resp_text = await response.text()
                    logger.error(f"获取TTS失败: {response.status}, 详情: {resp_text}")
                    return None

                # 处理 HTTP Chunked stream，每个 chunk 为一个 JSON 对象
                audio_data = bytearray()
                debug_count = 0 # 用于限制日志数量，防止刷屏
                async for line in response.content:
                    if debug_count < 5:
                        logger.debug(f"Raw Chunked Line: {repr(line)}")
                        debug_count += 1
                    if line:
                        line_str = line.decode("utf-8").strip()
                        if not line_str:
                            continue

                        try:
                            data = json.loads(line_str)
                            code = data.get("code", 0)
                            if code == 0 and data.get("data"):
                                chunk_audio = base64.b64decode(data["data"])
                                audio_data.extend(chunk_audio)
                            elif code == 20000000:
                                logger.info("语音合成完毕")
                                break
                            elif code != 0:
                                logger.error(
                                    f"TTS 合成出错: code={code}, message={data.get('message')}"
                                )
                                return None
                        except json.JSONDecodeError:
                            logger.error(
                                f"JSON decoding error in chunked response: {line_str}"
                            )
                            continue

                # 返回base64编码数据
                if not audio_data:
                    logger.warning(f"流结束但未收到任何音频数据:{audio_data}")
                    return None

                try:
                    base64_audio_data = base64.b64encode(audio_data).decode("utf-8")
                    base64_audio_data_wav = mp3_base64_to_wav_base64(base64_audio_data)
                    return base64_audio_data_wav
                except Exception as e:
                    logger.error(f"Base64 encoding failed: {e}")

        except Exception as e:
            logger.error(f"Request failed: {e}")
