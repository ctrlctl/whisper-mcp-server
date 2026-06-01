# Whisper MCP Server

语音转录 MCP Server，将 Whisper GPU 转录能力封装为标准 MCP tool，供多个 Agent 项目复用。

## 架构

```
┌─────────────────────────┐     stdio/SSE      ┌──────────────────────────┐
│  MCP Client (WSL)       │ ◄──────────────────► │  Whisper MCP Server      │
│  - video2gongzhonghao   │                      │  - Windows + RTX 3060    │
│  - KnowledgeTranslation │                      │  - openai-whisper + CUDA │
└─────────────────────────┘                      └──────────────────────────┘
```

## Tool: `transcribe`

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| source | string | (required) | URL 或本地文件路径 |
| language | string | "auto" | 语言代码，auto 时从音频中段采样检测 |
| model_name | string | "medium" | Whisper 模型大小 |
| output_format | string | "timestamped" | timestamped / srt / plain |

## 安装（Windows anaconda 环境）

```cmd
set HTTPS_PROXY=http://127.0.0.1:7897
pip install "mcp[cli]" openai-whisper yt-dlp
```

## 运行

```cmd
C:\Users\lqita\anaconda3\python.exe C:\Users\lqita\Documents\whisper-mcp-server\server.py
```

## 客户端配置

在 Kiro CLI 的 MCP 配置中添加（`~/.kiro/settings/mcp.json` 或项目级 `.kiro/settings/mcp.json`）：

```json
{
  "mcpServers": {
    "whisper": {
      "command": "cmd.exe",
      "args": ["/c", "C:\\Users\\lqita\\anaconda3\\python.exe", "C:\\Users\\lqita\\Documents\\whisper-mcp-server\\server.py"]
    }
  }
}
```
