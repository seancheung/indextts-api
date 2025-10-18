# IndexTTS2 OpenAI-Compatible TTS API

一个兼容 OpenAI TTS API 的 IndexTTS2 语音合成服务，提供简单易用的 HTTP REST API 接口。

## 功能特点

- ✅ **OpenAI API 兼容**: 完全兼容 OpenAI 的 `/v1/audio/speech` 接口
- 🎙️ **多种情感控制模式**: 支持说话人情感、参考音频情感、情感向量控制和情感文本描述
- 🌍 **多语言支持**: 支持中文、英文、日语等多种语言
- 🔐 **可选的 API Key 认证**: 支持通过环境变量设置 API Key
- 🎨 **自定义声音**: 通过上传音频样本创建自定义声音
- ⚡ **流式传输**: 支持音频流式传输，降低延迟
- 🔧 **灵活配置**: 支持情感权重控制、多种音频格式
- 🎭 **强大的情感表达能力**: IndexTTS2 具有突破性的情感表达和时长控制能力

## 系统要求

- Python 3.8+
- CUDA（可选，用于 GPU 加速）
- 预训练模型：IndexTTS2 模型文件（放在 checkpoints 目录）

## 安装

### 1. 克隆仓库

```bash
git clone https://github.com/your-repo/indextts-api.git
cd indextts-api
```

### 2. 安装依赖

```bash
# 安装 IndexTTS2 依赖
pip install -r IndexTTS2/requirements.txt

# 安装 API 服务依赖
pip install fastapi uvicorn soundfile librosa pydantic
```

### 3. 准备模型

确保 `checkpoints` 目录下有完整的模型文件：

```
checkpoints/
  ├── bpe.model           # BPE 分词模型
  ├── config.yaml         # 配置文件
  ├── gpt.pth            # GPT 模型权重
  ├── s2mel.pth          # S2Mel 模型权重
  ├── wav2vec2bert_stats.pt  # Wav2Vec2BERT 统计信息
  ├── feat1.pt           # 特征矩阵 1
  ├── feat2.pt           # 特征矩阵 2
  └── qwen0.6bemo4-merge/  # Qwen 情感模型
```

### 4. 准备声音文件

在 `voices` 目录下放置声音样本文件：

```
voices/
  ├── voice1.wav     # 音频样本（推荐 3-15 秒，采样率 >= 16kHz）
  ├── voice2.wav
  ├── voice3.wav
  └── emo/           # 情感参考音频目录（可选）
      ├── happy.wav  # 开心情感参考
      ├── sad.wav    # 悲伤情感参考
      ├── angry.wav  # 愤怒情感参考
      └── ...
```

注意：
- IndexTTS2 只需要音频文件（.wav），不需要对应的文本内容文件。
- `voices/emo/` 目录用于存放情感参考音频，在使用 `reference` 模式时可通过 `X-Emo-Reference` 请求头指定。

## 快速开始

### 启动服务

```bash
# 基本启动
python api.py

# 指定端口和主机
python api.py --host 0.0.0.0 --port 8000

# 启用 CORS
python api.py --allow-cors

# 启用 FP16 加速
python api.py --fp16

# 启用 CUDA 自定义核心
python api.py --cuda-kernel

# 启用 DeepSpeed 加速
python api.py --deepspeed

# 使用批处理脚本（Windows）
run_api.cmd
```

### 环境变量

```bash
# 设置 API Key（可选）
export OPENAI_API_KEY=your-secret-key

# 设置主机和端口
export HOST=0.0.0.0
export PORT=8000
```

## API 使用示例

### 1. 基本调用（使用说话人情感）

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "你好，欢迎使用 IndexTTS2 语音合成服务！",
    "voice": "voice1",
    "response_format": "wav"
  }' \
  --output speech.wav
```

### 2. 使用 API Key 认证

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Authorization: Bearer your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "这是一段需要认证的语音合成请求。",
    "voice": "voice1"
  }' \
  --output speech.wav
```

### 3. 使用参考音频情感控制（使用说话人音频）

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "X-Emo-Mode: reference" \
  -H "X-Emo-Weight: 0.65" \
  -d '{
    "model": "tts-1",
    "input": "这是一段带有情感参考的语音。",
    "voice": "voice1"
  }' \
  --output speech.wav
```

### 3b. 使用参考音频情感控制（指定情感参考音频）

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "X-Emo-Mode: reference" \
  -H "X-Emo-Weight: 0.65" \
  -H "X-Emo-Reference: sad" \
  -d '{
    "model": "tts-1",
    "input": "这是一段带有悲伤情感的语音。",
    "voice": "voice1"
  }' \
  --output speech.wav
```

### 4. 使用情感向量控制（8维情感向量）

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "X-Emo-Mode: vector" \
  -H "X-Emo-Weight: 0.8" \
  -H "X-Emo-Vector: 0,0,0.8,0,0,0,0,0" \
  -d '{
    "model": "tts-1",
    "input": "对不起嘛！我的记性真的不太好。",
    "voice": "voice1"
  }' \
  --output speech.wav
```

情感向量说明（8个维度）：
1. 喜（joy）
2. 怒（anger）
3. 哀（sadness）
4. 惧（fear）
5. 厌恶（disgust）
6. 低落（depression）
7. 惊喜（surprise）
8. 平静（calm）

### 5. 使用情感文本描述控制

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "X-Emo-Mode: text" \
  -H "X-Emo-Weight: 0.8" \
  -d '{
    "model": "tts-1",
    "input": "这些年的时光终究是错付了...",
    "voice": "voice1",
    "instructions": "极度悲伤"
  }' \
  --output speech.wav
```

### 6. 列出可用声音

```bash
curl http://localhost:8000/v1/voices
```

响应示例：
```json
{
  "voices": [
    {
      "id": "voice1",
      "name": "voice1",
      "preview_url": "http://localhost:8000/v1/voices/voice1/preview"
    },
    {
      "id": "voice2",
      "name": "voice2",
      "preview_url": "http://localhost:8000/v1/voices/voice2/preview"
    }
  ]
}
```

### 7. 预览声音

```bash
curl http://localhost:8000/v1/voices/voice1/preview --output preview.wav
```

### 8. 使用 ffplay 实时播放

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "你好，欢迎使用 IndexTTS2 语音合成服务！",
    "voice": "voice1",
    "response_format": "wav"
  }' | ffplay -autoexit -nodisp -i -
```

## Python 客户端示例

```python
import requests

# 基本调用
response = requests.post(
    "http://localhost:8000/v1/audio/speech",
    headers={
        "Content-Type": "application/json",
        # "Authorization": "Bearer your-secret-key"  # 如果需要认证
    },
    json={
        "model": "tts-1",
        "input": "你好，这是一段测试语音。",
        "voice": "voice1",
        "response_format": "wav"
    }
)

with open("output.wav", "wb") as f:
    f.write(response.content)

# 使用情感参考音频
response = requests.post(
    "http://localhost:8000/v1/audio/speech",
    headers={
        "Content-Type": "application/json",
        "X-Emo-Mode": "reference",
        "X-Emo-Weight": "0.65",
        "X-Emo-Reference": "sad"  # 使用 voices/emo/sad.wav 作为情感参考
    },
    json={
        "model": "tts-1",
        "input": "这些年的时光终究是错付了...",
        "voice": "voice1"
    }
)

with open("sad.wav", "wb") as f:
    f.write(response.content)

# 使用情感向量控制
response = requests.post(
    "http://localhost:8000/v1/audio/speech",
    headers={
        "Content-Type": "application/json",
        "X-Emo-Mode": "vector",
        "X-Emo-Weight": "0.8",
        "X-Emo-Vector": "0,0,0,0,0,0,1.0,0"  # 惊喜情感
    },
    json={
        "model": "tts-1",
        "input": "哇塞！这个爆率也太高了！欧皇附体了！",
        "voice": "voice1"
    }
)

with open("surprise.wav", "wb") as f:
    f.write(response.content)

# 使用情感文本描述
response = requests.post(
    "http://localhost:8000/v1/audio/speech",
    headers={
        "Content-Type": "application/json",
        "X-Emo-Mode": "text",
        "X-Emo-Weight": "0.8"
    },
    json={
        "model": "tts-1",
        "input": "快躲起来！是他要来了！",
        "voice": "voice1",
        "instructions": "You scared me to death! What are you, a ghost?"
    }
)

with open("scared.wav", "wb") as f:
    f.write(response.content)
```

## API 参数说明

### 请求体参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `model` | string | 否 | - | 模型名称（为了兼容性，会被忽略） |
| `input` | string | 是 | - | 要合成的文本（最大 4096 字符） |
| `voice` | string | 是 | - | 声音名称（来自 voices 目录） |
| `instructions` | string | 否 | null | 情感描述文本（仅在 text 模式下使用） |
| `response_format` | string | 否 | "wav" | 音频格式（wav, flac, pcm, mp3, opus, aac） |
| `speed` | float | 否 | 1.0 | 语速（保留用于兼容性，IndexTTS2 暂不支持） |
| `stream_format` | string | 否 | "audio" | 流格式（audio 或 sse，sse 暂不支持） |

### 自定义请求头

| 请求头 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `X-Emo-Mode` | string | "speaker" | 情感控制模式：<br>• `speaker`: 使用说话人音频的情感（默认）<br>• `reference`: 使用参考音频的情感<br>• `vector`: 使用自定义情感向量<br>• `text`: 使用情感文本描述 |
| `X-Emo-Weight` | float | 0.65 | 情感权重/混合比例（0.0-1.0） |
| `X-Emo-Vector` | string | - | 情感向量，8个逗号分隔的浮点数（仅 vector 模式） |
| `X-Emo-Reference` | string | - | 情感参考音频文件名（不含.wav扩展名），从 voices/emo/ 目录读取（仅 reference 模式） |

### 情感控制模式说明

1. **Speaker（说话人情感）**：直接使用说话人参考音频的情感特征
2. **Reference（参考音频情感）**：
   - 如果未指定 `X-Emo-Reference`，则使用说话人音频的情感特征
   - 如果指定了 `X-Emo-Reference`，则使用 `voices/emo/` 目录下对应的音频文件作为情感参考
3. **Vector（情感向量控制）**：通过 8 维情感向量精确控制情感表达
4. **Text（情感文本描述）**：通过自然语言描述控制情感（实验性功能）

## 音频格式支持

- ✅ **WAV**: 完全支持
- ✅ **FLAC**: 完全支持
- ✅ **PCM**: 完全支持
- ⚠️ **MP3/OPUS/AAC**: 基础支持（需要 ffmpeg 以获得更好的支持）

## 故障排除

### 1. 模型加载失败

```
RuntimeError: Model directory not found
```

**解决方案**：确保模型目录存在且包含所有必要文件
```bash
ls checkpoints/
# 应该包含: bpe.model, config.yaml, gpt.pth, s2mel.pth, wav2vec2bert_stats.pt, feat1.pt, feat2.pt, qwen0.6bemo4-merge/
```

### 2. 声音文件未找到

```
Voice 'xxx' not found
```

**解决方案**：确保 voices 目录包含对应的 .wav 文件
```bash
ls voices/
# voice1.wav voice2.wav voice3.wav ...
```

### 3. 采样率错误

**解决方案**：使用 ffmpeg 转换音频采样率
```bash
ffmpeg -i input.wav -ar 16000 output.wav
```

### 4. CUDA 内存不足

**解决方案**：
- 减少批处理大小
- 使用 CPU 模式（模型会自动检测）
- 启用 FP16 模式：`python api.py --fp16`
- 启用 DeepSpeed：`python api.py --deepspeed`

### 5. 情感向量参数错误

```
X-Emo-Vector must be 8 comma-separated floats
```

**解决方案**：确保提供正确格式的情感向量
```bash
# 正确格式：8个浮点数，逗号分隔，无空格
-H "X-Emo-Vector: 0.2,0.1,0.5,0,0,0.1,0,0.1"
```

### 6. 情感模式参数错误

```
Invalid X-Emo-Mode
```

**解决方案**：确保使用正确的情感控制模式
```bash
# 有效的模式：speaker, reference, vector, text
-H "X-Emo-Mode: reference"
```

## 性能优化建议

1. **GPU 加速**: 使用 CUDA GPU 可以显著提升合成速度
2. **FP16 模式**: 启用 `--fp16` 可以减少显存占用并提升速度
3. **CUDA 自定义核心**: 启用 `--cuda-kernel` 可以进一步优化 BigVGAN 性能
4. **DeepSpeed**: 对于批量推理，启用 `--deepspeed` 可以获得更好的性能
5. **音频质量**: 提供高质量的音频样本（清晰、无噪音、3-15秒）可以获得更好的合成效果
6. **文本长度**: 较长的文本会自动分段处理，建议单次请求不超过 4096 字符

## 与 OpenAI API 的兼容性

本 API 设计为与 OpenAI TTS API 兼容，可以作为替代品使用。主要区别：

| 特性 | OpenAI API | IndexTTS2 API |
|------|------------|---------------|
| 端点 | ✅ `/v1/audio/speech` | ✅ `/v1/audio/speech` |
| 认证 | ✅ Bearer Token | ✅ Bearer Token（可选） |
| 基本参数 | ✅ model, input, voice | ✅ 完全兼容 |
| 预设声音 | ✅ 11 种预设 | ⚠️ 自定义声音 |
| 自定义声音 | ❌ 不支持 | ✅ 支持 |
| 情感控制 | ❌ 无 | ✅ 4 种模式 |
| 情感向量 | ❌ 无 | ✅ 8 维精确控制 |
| 指令控制 | ✅ instructions | ✅ instructions（情感文本模式） |
| 语速控制 | ✅ speed | ⚠️ 暂不支持 |

## 命令行参数

```bash
python api.py [OPTIONS]

Options:
  --host TEXT              主机地址（默认: 0.0.0.0）
  --port INTEGER           端口号（默认: 8000）
  --model-dir TEXT         模型目录路径（默认: ./checkpoints）
  --allow-cors            启用 CORS 支持
  --cors-origins TEXT     允许的 CORS 来源（默认: *）
  --fp16                  启用 FP16 推理加速
  --deepspeed             启用 DeepSpeed 加速
  --cuda-kernel           启用 CUDA 自定义核心加速
  --help                  显示帮助信息
```

## 项目结构

```
indextts-api/
├── api.py                 # FastAPI 主应用
├── README.md              # 本文件
├── API.md                 # API 接口文档
├── run_api.cmd            # Windows 启动脚本
├── run_app.cmd            # WebUI 启动脚本
├── voices/                # 声音样本目录
│   ├── voice1.wav
│   ├── voice2.wav
│   ├── ...
│   └── emo/               # 情感参考音频目录（可选）
│       ├── happy.wav
│       ├── sad.wav
│       ├── angry.wav
│       └── ...
├── checkpoints/           # 模型文件目录
│   ├── bpe.model
│   ├── config.yaml
│   ├── gpt.pth
│   ├── s2mel.pth
│   ├── wav2vec2bert_stats.pt
│   ├── feat1.pt
│   ├── feat2.pt
│   └── qwen0.6bemo4-merge/
├── IndexTTS2/             # IndexTTS2 核心库
│   ├── indextts/
│   └── ...
├── outputs/               # 生成的音频文件
└── examples/              # 示例音频文件
```

## 许可证

本项目基于 Apache License 2.0 开源。IndexTTS2 模型遵循其自身的许可证。

## 相关链接

- [IndexTTS2 官方仓库](https://github.com/X-LANCE/IndexTTS2)
- [IndexTTS2 论文](https://arxiv.org/abs/2506.21619)
- [OpenAI TTS API 文档](https://platform.openai.com/docs/guides/text-to-speech)

## 贡献

欢迎提交 Issue 和 Pull Request！

## 致谢

感谢 IndexTTS2 团队提供的优秀开源模型。

## 更新日志

### v1.0.0
- ✅ 实现 OpenAI 兼容的 TTS API
- ✅ 支持 4 种情感控制模式
- ✅ 支持 8 维情感向量精确控制
- ✅ 支持自定义声音
- ✅ 支持多种音频格式
- ✅ 支持 API Key 认证
- ✅ 支持 CORS
- ✅ 支持 FP16/DeepSpeed/CUDA 核心加速

