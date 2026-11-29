# MiniAIMinecraftModel-MiniGPT2
从零手写的 200 万参数迷你 GPT-2 中文对话模型：1000 词表 + 规则层 + OpenAI 兼容本地接口，CPU 可训可跑。

# mini-gpt2-lele

> 一个从零手写的约 200 万参数迷你 GPT-2 中文对话模型：1000 词表 + 规则层 + OpenAI 格式本地接口，CPU 可训、可跑、可接入任意客户端。

![params](https://img.shields.io/badge/params-~2.0M-blue) ![vocab](https://img.shields.io/badge/vocab-1000-green) ![api](https://img.shields.io/badge/API-OpenAI%20compatible-orange) ![device](https://img.shields.io/badge/device-CPU%20OK-lightgrey)

不用下载大模型、不调云端 API：这是一个**自己写结构、自己造语料、自己反向传播**的小玩具。`model.py` 是标准的 decoder-only GPT-2（因果自注意力 + GELU MLP + 权重共享），`train.py` 是真训练；外面再包一层规则兜底和一个 OpenAI 兼容的 HTTP 服务，于是它能被 Cherry Studio、LobeChat、OpenAI SDK 或你自己的网页直接当模型用。

名字随便起的，脾气写在 `rules.py` 里：问它是谁很配合，骂它一句回你「那咋了」，发神秘数字就装傻。

---

## 特性

- **真·小模型**：4 层 / 6 头 / 192 维 / 上下文 128，约 200 万参数，权重 `ckpt.pt` 约 9.7 MB
- **真·训练**：AdamW + 余弦退火 + warmup + 梯度裁剪，2 核 CPU 约 5~8 分钟跑完 900 步
- **固定 1000 词表**：6 个控制符 + 17 个「祖传神秘词」+ 按频率补足，最长匹配优先
- **三层回复策略**：规则层 → 模型采样 → ELIZA 式反问兜底，规则题答得死准
- **OpenAI 兼容接口**：`/v1/chat/completions`，支持 `stream=true` 的 SSE 逐字输出
- **零外部数据**：语料由 `corpus.py` 用固定种子确定性生成，3600+ 条、约 17 万字

## 目录结构

```
mini-gpt2-lele/
├── tokenizer.py       # 1000 词表构建 + 编解码（神秘词最长匹配）
├── corpus.py          # 语料工厂：手写种子 + 模板槽位 + 知识表
├── model.py           # GPT-2 结构、采样生成、权重加载
├── train.py           # 训练脚本，产出 ckpt.pt
├── rules.py           # 硬规则 + 闲聊规则 + ELIZA 兜底
├── server.py          # FastAPI 服务，OpenAI 格式接口
├── chat.py            # 命令行聊天 / 规则自测（--test 不加载模型）
├── test_api.py        # 接口自测
├── vocab.json         # 生成好的词表
├── ckpt.pt            # 训好的权重
└── requirements.txt   # 依赖
```

## 快速开始

环境：Python 3 + PyTorch 2.2+（`requirements.txt`），CPU 即可，无需 GPU。

```bash
# 1. 装依赖（建议 CPU 版 torch，省 2GB）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fastapi uvicorn requests

# 2. 生成词表（已有 vocab.json 可跳过）
python tokenizer.py

# 3. 训练，产出 ckpt.pt（包里已带训好的权重，可跳过）
python train.py --steps 900

# 4. 起服务
python server.py                      # 默认 127.0.0.1:8000
```

先验证规则层，**不需要模型、秒出结果**：

```bash
python chat.py --test
```

命令行直接聊：

```bash
python chat.py            # 输入 exit 退出
```

同一 Wi-Fi 下给手机 / 别的设备用：

```bash
python server.py --host 0.0.0.0 --port 8000
```

## 接口用法

| 项 | 值 |
|---|---|
| base_url | `http://127.0.0.1:8000/v1` |
| model | `mini-gpt2-lele` |
| api_key | 随便填，不传也行 |

端点：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持流式）、`POST /v1/completions`（老接口）。

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mini-gpt2-lele","messages":[{"role":"user","content":"你有病吧"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-lele-local")
r = client.chat.completions.create(
    model="mini-gpt2-lele",
    messages=[{"role": "user", "content": "我是灭霸"}],
)
print(r.choices[0].message.content)   # 灭建国是谁呀
```

`stream=True` 时服务端按字推 SSE，前端直接做打字机效果。注意这是**先算完整回复再逐字推送**的流式，不是逐 token 生成。

服务起来后跑一遍全量自测：

```bash
python test_api.py
```

## 回复是怎么来的

`server.py::reply()` 按顺序走三层：

1. **规则层**（`rules.py`）：`我是X` 取首字当姓接「建国/桂芬/火器/狗剩」问回去；含「有病」「狗屎」随机回「那咋了 / 受着呗 / Eliza 可以」；「建国 / 桂花 / 翠花 是谁呀」有固定人设；`20-18是啥` 答「等于 2」；单独发神秘词答「这词我词表里有，但我不告诉你啥意思」；问候、道谢、告别走小闲聊规则。
2. **模型层**：拼 `<bos><user>输入<bot>` 作为 prompt，采样参数 `temperature=0.8 / top_k=40 / top_p=0.9 / repetition_penalty=1.2`，最多生成 96 token。
3. **兜底层**：输出过短或三连复读（`_degenerate`）时，退到 ELIZA 式反问，例如「你说「我今天考试考砸了」，是怎么想到这个的？」

## 模型与训练

| 配置 | 值 |
|---|---|
| 结构 | `n_layer=4, n_head=6, n_embd=192, block_size=128` |
| 参数量 | 约 200 万（嵌入与输出头权重共享） |
| 优化 | AdamW `lr=3e-4`、余弦退火、5% warmup、梯度裁剪 1.0、dropout 0.1 |
| 数据 | 语料 9:1 切训练/验证，随机取 128-token 窗口 |

调参示例：

```bash
# 训得更久
python train.py --steps 2000 --batch 32

# 缩到约 70 万参数，单步更快
python train.py --embd 128 --layers 3 --block 96
```

小提示：`train.py` 以 `--steps` 为准换算轮数，`--epochs` 实际不生效；默认 batch 是 32。

## 词表与神秘词

固定 6 个控制符：`<pad> <bos> <eos> <unk> <user> <bot>`，外加 17 个整体成 token 的神秘词：

`91 67 78 666 250 114514 5418 5478 5491 我是臭乐乐 扎口 臭臭 乐乐 嘎比嘎比 林妈妈冇嘎哔哔吧 20-18是啥 用户是谁呀`

编码策略是**最长匹配优先**：先试多字神秘词 / 合并词，再试单字，认不得的落到 `<unk>`。所以「我是臭乐乐」是 1 个 token，「我是王小明」是 4 个。

## 语料

`corpus.py` 用种子 `20261129` 确定性生成，输出格式一行一条：`<user>用户话<bot>回复<eos>`。

- 70 条手写种子：自我介绍、日常、情绪、Minecraft、编程
- 模板 × 槽位：物品 × 动作、生物 × 行为、版本 × 问题、技术问答
- 39 条知识表概念 × 6 种问法 × 3 种答法（红石、命令方块、附魔、API、token……）
- 规则样本也一起灌进去，让模型自己也会说那几句
- 随机加「哎 / 对了 / 问一下」口语前缀扩问法

## 局限

- 200 万参数 + 17 万字语料，本质是「会说话的鹦鹉」：规则题准，开放题会说胡话。
- 接口只取 `messages` 里**最后一条 user 内容**，没有多轮上下文拼接，暂时不具备真正的对话记忆。
- `stream=True` 是生成完毕后逐字推送的 SSE，非逐 token 实时生成。
- 服务默认绑定 `127.0.0.1`；改 `--host 0.0.0.0` 会暴露到局域网，鉴权形同虚设（api_key 任意），别直接放到公网。
- 这是教学 / 练手项目，不是生产级助手。

想让它更聪明，按性价比排序：**加语料 > 加训练步数 > 把词表从 1000 扩到 4000**。

## 常见问题

**`ckpt.pt` 是什么？** 训练好的 PyTorch 权重，含 `model` / `config` / `vocab_size` / `steps` 等字段，由 `model.py::load_model()` 加载。删掉它可以重训，但跑 `chat.py`、`server.py` 前必须有一份。

**不训练能直接跑吗？** 能。包里已带 `vocab.json` 和 `ckpt.pt`，直接 `python server.py` 即可；`chat.py --test` 连权重都不用。

**端口被占了？** `python server.py --port 1234`，客户端 base_url 跟着改。

## 许可证

[MIT](LICENSE) © 2026 mini-gpt2-lele contributors

---


