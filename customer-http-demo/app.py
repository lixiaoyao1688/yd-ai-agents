# 让类型注解延迟求值，避免某些类型在函数或类定义时尚未准备好。
from __future__ import annotations

# json 用来解析 Qwen3 生成的工具调用，并构造 OpenAI 兼容的 JSON 响应。
import json
# os 用来读取系统环境变量，例如模型路径。
import os
# re 用来从模型输出中提取 <tool_call> 标签里的 JSON。
import re
# time 用来生成 OpenAI 兼容响应中的 Unix 时间戳。
import time
# uuid 用来为聊天响应和每次工具调用生成唯一 ID。
import uuid
# Any 表示可接收不同 JSON 数据类型；Optional 表示字段也可以为 None。
from typing import Any, Iterator, Optional

# PyTorch：负责张量、CUDA、推理模式等底层计算。
import torch
# FastAPI：负责创建 HTTP 服务、注册接口路由以及返回 HTTP 错误。
from fastapi import FastAPI, HTTPException
# StreamingResponse 用来返回 Mastra/AI SDK 能识别的 OpenAI SSE 流式响应。
from fastapi.responses import StreamingResponse
# Pydantic：负责定义请求/响应结构并自动校验参数。
from pydantic import BaseModel, Field
# PEFT：负责把训练得到的 LoRA adapter 挂载到基座模型上。
from peft import PeftModel
# Transformers：负责加载 Qwen3 的模型、分词器和 4-bit 量化配置。
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# 优先读取环境变量 BASE_MODEL_PATH；没有设置时使用本地默认路径。
BASE_MODEL_PATH = os.getenv(
    # 环境变量名称。
    "BASE_MODEL_PATH",
    # 环境变量不存在时使用的默认基座模型目录。
    "F:/models/Qwen3-8B",
)

# 优先读取环境变量 ADAPTER_PATH；没有设置时使用训练输出目录。
ADAPTER_PATH = os.getenv(
    # 环境变量名称。
    "ADAPTER_PATH",
    # 训练完成后保存 LoRA adapter 的默认目录。
    "C:/Users/Administrator/Desktop/wangba/yd-ai-agents/customer-service-qlora/"
    "saves/Qwen3-8B/customer-service-qlora",
)

# 默认系统提示词，用于限定模型的客服身份、回答方式和信息边界。
SYSTEM_PROMPT = """你是专业、耐心、克制的电商客服。
回答时先承接用户问题或情绪，再说明需要的信息或依据，最后给出明确下一步。
不要编造订单、库存、物流、退款、保修、价格等实时或政策信息。
涉及订单、库存、物流、退款状态时，需要用户提供必要信息，并说明需要查询系统。
"""


# 定义 POST /chat 接口接收的 JSON 请求体。
class ChatRequest(BaseModel):
    # ... 表示 message 是必填字段；min_length=1 禁止传入空字符串。
    message: str = Field(..., min_length=1, description="用户消息")
    # system 是可选字段；不传时为 None，接口会改用上面的 SYSTEM_PROMPT。
    system: Optional[str] = Field(
        # 默认没有自定义 system prompt。
        default=None,
        # 这段描述会显示在 FastAPI 自动生成的 Swagger 文档中。
        description="可选 system prompt",
    )
    # 最多生成多少个新 token；默认 256，并限制在 16～1024 之间。
    max_new_tokens: int = Field(default=256, ge=16, le=1024)
    # 采样温度；越高通常越随机，等于 0 时走贪心解码。
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # nucleus sampling 的累计概率阈值，只在采样模式下真正发挥作用。
    top_p: float = Field(default=0.8, ge=0.0, le=1.0)


# 定义 POST /chat 成功时返回的 JSON 结构。
class ChatResponse(BaseModel):
    # 模型生成的客服回答。
    reply: str
    # 本次推理使用的基座模型路径。
    base_model: str
    # 本次推理挂载的 LoRA adapter 路径。
    adapter: str


# 定义 OpenAI 兼容的 POST /v1/chat/completions 请求体。
class OpenAIChatRequest(BaseModel):
    # 模型 ID 主要用于协议兼容和响应回显，本服务始终使用已加载的本地 QLoRA。
    model: str = "local-qwen3-8b-lora"
    # 保存 system、user、assistant 和 tool 等多轮消息。
    messages: list[dict[str, Any]]
    # 保存 Mastra 提供给模型的工具定义；普通聊天时可以不传。
    tools: Optional[list[dict[str, Any]]] = None
    # 保存工具选择策略，例如 auto、none 或指定工具；当前由 Qwen3 自己判断。
    tool_choice: Optional[Any] = None
    # 兼容 OpenAI 常用的最大生成 token 参数。
    max_tokens: Optional[int] = Field(default=256, ge=1, le=2048)
    # 兼容部分新版客户端使用的最大生成 token 参数。
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=2048)
    # 控制生成随机性；为 0 时使用确定性解码。
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    # 控制 nucleus sampling 的累计概率范围。
    top_p: float = Field(default=0.8, ge=0.0, le=1.0)
    # 表示客户端是否需要 SSE 流式响应；Mastra Studio 通常会启用它。
    stream: bool = False


# 匹配 Qwen3 chat template 约定的 <tool_call>JSON</tool_call> 输出。
TOOL_CALL_PATTERN = re.compile(
    # 非贪婪地取得标签内部 JSON，并允许标签中出现换行和空格。
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    # 让正则表达式中的点号也能匹配换行符。
    re.DOTALL,
)


# 创建 FastAPI 应用；title 和 version 会显示在 /docs 页面。
app = FastAPI(title="Customer Service LoRA Demo", version="0.1.0")

# 模型和分词器先设置为 None，之后在服务启动时加载一次并全局复用。
tokenizer = None
model = None


# 加载分词器、4-bit 基座模型和 LoRA adapter。
def load_model() -> None:
    # 声明下面修改的是模块级全局变量，而不是函数内部的局部变量。
    global tokenizer, model

    # 如果模型和分词器都已加载，直接返回，避免重复占用显存。
    if model is not None and tokenizer is not None:
        return

    # 配置 bitsandbytes 4-bit 量化，以显著减少 8B 模型的显存占用。
    quantization_config = BitsAndBytesConfig(
        # 加载模型时把基座权重量化成 4-bit。
        load_in_4bit=True,
        # NF4 是常用于 QLoRA 的 4-bit 数据格式。
        bnb_4bit_quant_type="nf4",
        # 实际矩阵计算时使用 float16，而不是直接用 4-bit 做计算。
        bnb_4bit_compute_dtype=torch.float16,
        # 对量化参数再做一次量化，进一步节省少量显存。
        bnb_4bit_use_double_quant=True,
    )

    # 从基座模型目录加载 Qwen3 分词器和它自带的对话模板。
    tokenizer = AutoTokenizer.from_pretrained(
        # 本地基座模型目录。
        BASE_MODEL_PATH,
        # 允许执行模型仓库中自定义的 tokenizer 代码。
        trust_remote_code=True,
        # 只读取本地文件，不尝试访问 Hugging Face 下载缺失文件。
        local_files_only=True,
    )

    # 从本地目录加载用于文本生成的 Qwen3 基座模型。
    base_model = AutoModelForCausalLM.from_pretrained(
        # 本地基座模型目录。
        BASE_MODEL_PATH,
        # 应用上面定义的 bitsandbytes 4-bit 量化配置。
        quantization_config=quantization_config,
        # 指定非量化计算使用 float16；新版 Transformers 更推荐参数名 dtype。
        torch_dtype=torch.float16,
        # 让 Transformers 自动把模型放到可用 GPU 上。
        device_map="auto",
        # 允许加载模型仓库中的自定义实现。
        trust_remote_code=True,
        # 强制只使用本地模型文件。
        local_files_only=True,
    )

    # 把 ADAPTER_PATH 中训练得到的 LoRA 权重挂载到基座模型。
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    # 切换到推理模式，关闭 dropout 等只在训练阶段使用的行为。
    model.eval()


# 注册 FastAPI 启动事件；服务开始接收请求前会执行一次。
# 注意：on_event 在新版 FastAPI 中已被标记为弃用，但目前仍可运行；推荐方案是 lifespan。
@app.on_event("startup")
def startup() -> None:
    # 启动阶段提前加载模型，避免第一次聊天请求才开始等待模型加载。
    load_model()


# 注册 GET /health 健康检查接口。
@app.get("/health")
def health() -> dict[str, object]:
    # 返回模型加载状态、CUDA 状态、GPU 名称和模型路径。
    return {
        # 只有模型和分词器都不为 None 时才认为服务准备就绪。
        "ok": model is not None and tokenizer is not None,
        # 当前 PyTorch 是否能够使用 CUDA。
        "cuda": torch.cuda.is_available(),
        # 有 CUDA 时返回第 0 张 GPU 的名称，否则返回 null。
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        # 回显基座模型路径，便于确认服务加载了哪一个模型。
        "base_model": BASE_MODEL_PATH,
        # 回显 LoRA adapter 路径。
        "adapter": ADAPTER_PATH,
    }


# 注册 POST /chat 接口，并声明成功响应必须符合 ChatResponse。
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # 正常情况下模型已在 startup 中加载；这里再次调用可作为兜底。
    load_model()

    # 按 Qwen3 对话模板需要的 role/content 格式组织本轮消息。
    messages = [
        # 请求提供自定义 system 时使用它，否则使用默认客服提示词。
        {"role": "system", "content": req.system or SYSTEM_PROMPT},
        # 把请求中的 message 作为用户消息。
        {"role": "user", "content": req.message},
    ]

    # 使用 tokenizer 自带的 Qwen3 chat template 把消息转换成模型提示词。
    prompt = tokenizer.apply_chat_template(
        # 上面构造的 system 和 user 消息。
        messages,
        # 此处先生成字符串，下一步再统一转成 PyTorch 张量。
        tokenize=False,
        # 在提示词末尾追加 assistant 起始标记，告诉模型现在应该回答。
        add_generation_prompt=True,
        # 关闭 Qwen3 思考模式，避免接口返回 <think> 推理过程。
        enable_thinking=False,
    )
    # 将提示词分词并转为 PyTorch 张量，再移动到模型所在设备。
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    # 关闭梯度记录，降低推理显存占用并提高生成速度。
    with torch.inference_mode():
        # 根据输入 token 自回归生成新的 token。
        generated = model.generate(
            # 展开 inputs，把 input_ids、attention_mask 等作为关键字参数传入。
            **inputs,
            # 限制最多生成的 token 数量。
            max_new_tokens=req.max_new_tokens,
            # temperature 大于 0 时采样；等于 0 时采用确定性的贪心解码。
            do_sample=req.temperature > 0,
            # 控制随机性；temperature 越高，输出通常越发散。
            temperature=req.temperature,
            # 只从累计概率达到 top_p 的候选 token 中采样。
            top_p=req.top_p,
            # 生成 EOS token 时结束输出。
            eos_token_id=tokenizer.eos_token_id,
            # 批处理补齐 token；若没有 pad token，则退回使用 eos token。
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    # generated 同时包含输入提示词和新生成内容；这里切掉输入部分。
    output_ids = generated[0][inputs["input_ids"].shape[1] :]
    # 把新生成的 token 解码为文本，去掉特殊 token 和首尾空白。
    reply = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    # 按 ChatResponse 结构返回回答及本次使用的模型路径。
    return ChatResponse(
        reply=reply,
        base_model=BASE_MODEL_PATH,
        adapter=ADAPTER_PATH,
    )


# 把 AI SDK 可能发送的分段 content 转为 Qwen3 chat template 更容易处理的字符串。
def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # 创建新列表，避免直接修改请求对象中的原始消息。
    normalized: list[dict[str, Any]] = []

    # 逐条处理 OpenAI 格式的消息。
    for original in messages:
        # 复制当前消息，同时保留 tool_calls 和 tool_call_id 等协议字段。
        message = dict(original)
        # 读取消息正文；它通常是字符串，也可能是 AI SDK 的内容片段数组。
        content = message.get("content")

        # 内容是数组时，把其中的文本片段合并成一个字符串。
        if isinstance(content, list):
            # 保存从多个内容片段中提取出的文本。
            text_parts: list[str] = []
            # 逐个检查消息内容片段。
            for part in content:
                # OpenAI 文本片段通常是带有 text 字段的对象。
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    # 把文本片段加入待合并列表。
                    text_parts.append(part["text"])
                # 如果片段本身就是字符串，也直接保留。
                elif isinstance(part, str):
                    # 把字符串片段加入待合并列表。
                    text_parts.append(part)
            # 使用换行符合并片段，作为 Qwen3 最终看到的消息正文。
            message["content"] = "\n".join(text_parts)
        # 工具结果可能是 JSON 对象，需要先转成字符串再交给对话模板。
        elif content is not None and not isinstance(content, str):
            # 序列化时保留中文字符，避免提示词中出现大量 Unicode 转义。
            message["content"] = json.dumps(content, ensure_ascii=False)

        # 把处理完成的消息加入结果列表。
        normalized.append(message)

    # 返回适合传入 tokenizer.apply_chat_template 的消息列表。
    return normalized


# 从 Qwen3 生成文本中解析一个或多个标准 OpenAI 工具调用。
def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    # 创建列表，用来保存成功解析的工具调用。
    tool_calls: list[dict[str, Any]] = []

    # 查找模型输出中的每一个 <tool_call> 标签。
    for match in TOOL_CALL_PATTERN.finditer(text):
        # 尝试把标签内部内容解析成 JSON。
        try:
            # match.group(1) 是正则表达式捕获到的 JSON 字符串。
            data = json.loads(match.group(1))
        # 模型偶尔可能生成不完整 JSON，此时忽略该无效工具调用。
        except json.JSONDecodeError:
            # 继续检查输出中是否还有其他合法工具调用。
            continue

        # 读取模型选择的工具名称。
        name = data.get("name")
        # 读取模型为工具生成的参数，缺失时使用空对象。
        arguments = data.get("arguments", {})

        # 没有合法工具名称时不能交给 Mastra 执行。
        if not isinstance(name, str) or not name:
            # 跳过当前无效调用。
            continue

        # OpenAI 协议要求 function.arguments 是 JSON 字符串而不是对象。
        if isinstance(arguments, str):
            # 参数已经是字符串时直接使用。
            arguments_json = arguments
        # 参数是对象时将其序列化成 JSON 字符串。
        else:
            # ensure_ascii=False 可以让日志中的中文参数保持可读。
            arguments_json = json.dumps(arguments, ensure_ascii=False)

        # 添加一条符合 OpenAI Chat Completions 协议的工具调用。
        tool_calls.append(
            # 每条工具调用都包含 ID、类型和函数信息。
            {
                # 唯一 ID 用于关联后续 Mastra 返回的工具执行结果。
                "id": f"call_{uuid.uuid4().hex}",
                # 当前只支持 function 类型的工具。
                "type": "function",
                # 保存工具名称及其 JSON 参数字符串。
                "function": {
                    # 回显 Qwen3 选择的工具名称。
                    "name": name,
                    # 回显 Qwen3 为该工具生成的参数。
                    "arguments": arguments_json,
                # 结束 function 对象。
                },
            # 结束单条工具调用对象。
            }
        # 结束 append 调用。
        )

    # 返回全部成功解析的工具调用；没有命中时返回空列表。
    return tool_calls


# 使用 OpenAI 格式的消息和工具定义执行一次本地 QLoRA 推理。
def generate_openai_completion(req: OpenAIChatRequest) -> dict[str, Any]:
    # 正常情况下模型已在 startup 阶段加载；再次调用可作为兜底。
    load_model()

    # 兼容两种最大 token 参数，并在都没有提供时使用 256。
    max_new_tokens = req.max_completion_tokens or req.max_tokens or 256
    # 规范化消息内容，确保 Qwen3 对话模板可以正确读取。
    messages = normalize_messages(req.messages)

    # 使用 Qwen3 自带模板，同时把 Mastra 提供的工具定义加入提示词。
    prompt = tokenizer.apply_chat_template(
        # 传入完整消息历史，包括工具调用结果。
        messages,
        # 有工具时传入工具数组；无工具时传入 None。
        tools=req.tools or None,
        # 先生成字符串，随后统一转换为 PyTorch 张量。
        tokenize=False,
        # 在提示词末尾添加 assistant 开始标记。
        add_generation_prompt=True,
        # 关闭思考输出，减少延迟并避免把 <think> 暴露给 Mastra。
        enable_thinking=False,
    )
    # 将提示词分词并移动到模型当前所在设备。
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)

    # 创建生成参数对象，公共参数在采样和非采样模式下都会使用。
    generation_args: dict[str, Any] = {
        # 限制本次最多生成的新 token 数量。
        "max_new_tokens": max_new_tokens,
        # temperature 大于 0 时启用随机采样，否则使用确定性解码。
        "do_sample": req.temperature > 0,
        # 生成 EOS token 时停止。
        "eos_token_id": tokenizer.eos_token_id,
        # tokenizer 没有 pad token 时使用 eos token 作为填充 token。
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    # 结束基础生成参数对象。
    }

    # 只有启用采样时才传入 temperature 和 top_p，避免贪心模式产生无效参数警告。
    if req.temperature > 0:
        # 设置采样温度。
        generation_args["temperature"] = req.temperature
        # 设置 nucleus sampling 的累计概率阈值。
        generation_args["top_p"] = req.top_p

    # 关闭梯度计算，减少推理显存占用。
    with torch.inference_mode():
        # 根据提示词和生成参数执行本地模型推理。
        generated = model.generate(
            # 展开 input_ids 和 attention_mask 等输入张量。
            **inputs,
            # 展开上面构造的生成参数。
            **generation_args,
        # 结束模型生成调用。
        )

    # 去掉 generated 中原始提示词的 token，只保留新生成部分。
    output_ids = generated[0][inputs["input_ids"].shape[1] :]
    # 把新生成 token 解码为普通文本。
    generated_text = tokenizer.decode(
        # 传入需要解码的新 token。
        output_ids,
        # 删除模型控制符等特殊 token。
        skip_special_tokens=True,
    # 去除回复首尾多余空白。
    ).strip()

    # 尝试从生成文本中提取 Qwen3 工具调用。
    tool_calls = parse_tool_calls(generated_text)

    # 如果成功解析到工具调用，则让 Mastra 进入工具执行阶段。
    if tool_calls:
        # assistant 消息正文为空，具体操作放在 tool_calls 中。
        message: dict[str, Any] = {
            # 标记消息来自 assistant。
            "role": "assistant",
            # 工具调用阶段没有普通文字正文。
            "content": None,
            # 返回解析后的一个或多个工具调用。
            "tool_calls": tool_calls,
        # 结束 assistant 工具调用消息。
        }
        # OpenAI finish_reason 使用 tool_calls 告知 Mastra 继续执行工具。
        finish_reason = "tool_calls"
    # 没有工具调用时，当前生成文本就是最终客服回复。
    else:
        # 构造普通 assistant 文本消息。
        message = {
            # 标记消息来自 assistant。
            "role": "assistant",
            # 返回 QLoRA 生成的客服文本。
            "content": generated_text,
        # 结束普通 assistant 消息。
        }
        # stop 表示本轮生成正常结束，不需要继续调用工具。
        finish_reason = "stop"

    # 统计输入提示词使用的 token 数量。
    prompt_tokens = int(inputs["input_ids"].shape[1])
    # 统计模型新生成的 token 数量。
    completion_tokens = int(output_ids.shape[0])

    # 返回符合 OpenAI 非流式 Chat Completions 格式的完整对象。
    return {
        # 为本次聊天生成唯一响应 ID。
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        # 声明对象类型为聊天补全。
        "object": "chat.completion",
        # 返回当前 Unix 时间戳。
        "created": int(time.time()),
        # 回显客户端请求中的模型 ID。
        "model": req.model,
        # choices 数组保存模型本轮唯一的候选回复。
        "choices": [
            # 定义第 0 个候选结果。
            {
                # 当前服务只生成一个候选，所以索引固定为 0。
                "index": 0,
                # 返回普通回答或工具调用消息。
                "message": message,
                # 告诉 Mastra 本轮停止原因。
                "finish_reason": finish_reason,
            # 结束候选结果对象。
            }
        # 结束 choices 数组。
        ],
        # 提供基础 token 用量统计，兼容 AI SDK 的响应解析。
        "usage": {
            # 返回输入 token 数量。
            "prompt_tokens": prompt_tokens,
            # 返回输出 token 数量。
            "completion_tokens": completion_tokens,
            # 返回输入和输出 token 总数。
            "total_tokens": prompt_tokens + completion_tokens,
        # 结束 usage 对象。
        },
    # 结束 OpenAI 兼容响应对象。
    }


# 把已完成的推理结果转换为 OpenAI SSE 格式；当前是生成完毕后一次性发送。
def stream_openai_completion(completion: dict[str, Any]) -> Iterator[str]:
    # 读取非流式响应中的 assistant 消息。
    message = completion["choices"][0]["message"]
    # 读取本轮结束原因，可能是 stop 或 tool_calls。
    finish_reason = completion["choices"][0]["finish_reason"]
    # 创建每个 SSE 数据块共用的基础字段。
    chunk_base = {
        # 流式数据块沿用同一个响应 ID。
        "id": completion["id"],
        # 声明对象类型为流式聊天补全数据块。
        "object": "chat.completion.chunk",
        # 沿用非流式响应创建时间。
        "created": completion["created"],
        # 沿用客户端请求的模型 ID。
        "model": completion["model"],
    # 结束基础字段对象。
    }

    # 先发送 assistant 角色，符合 OpenAI 流式响应习惯。
    role_chunk = {
        # 合并响应公共字段。
        **chunk_base,
        # choices 中返回角色增量。
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    # 结束角色数据块。
    }
    # 使用 SSE 的 data: 前缀发送 JSON，并用两个换行符结束事件。
    yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

    # 工具调用消息需要通过 delta.tool_calls 返回给 Mastra。
    if message.get("tool_calls"):
        # 遍历本轮产生的所有工具调用。
        for index, tool_call in enumerate(message["tool_calls"]):
            # 创建单条工具调用增量数据块。
            tool_chunk = {
                # 合并响应公共字段。
                **chunk_base,
                # choices 中返回工具调用增量。
                "choices": [
                    # 定义第 0 个候选的增量内容。
                    {
                        # 当前只有一个候选结果。
                        "index": 0,
                        # 在 delta 中发送工具调用信息。
                        "delta": {
                            # OpenAI 流式协议要求 tool_calls 是数组。
                            "tool_calls": [
                                # 发送当前工具调用的完整函数名和参数。
                                {
                                    # 工具调用在本轮数组中的索引。
                                    "index": index,
                                    # 工具调用唯一 ID。
                                    "id": tool_call["id"],
                                    # 工具类型固定为 function。
                                    "type": "function",
                                    # 发送函数名称及 JSON 参数字符串。
                                    "function": tool_call["function"],
                                # 结束工具调用增量对象。
                                }
                            # 结束 tool_calls 数组。
                            ]
                        # 结束 delta 对象。
                        },
                        # 内容数据块尚未表示整轮结束。
                        "finish_reason": None,
                    # 结束候选增量对象。
                    }
                # 结束 choices 数组。
                ],
            # 结束工具调用数据块。
            }
            # 将工具调用数据块编码为 SSE 事件并发送。
            yield f"data: {json.dumps(tool_chunk, ensure_ascii=False)}\n\n"
    # 普通回答则通过 delta.content 发送给 Mastra。
    else:
        # 创建普通文本增量数据块。
        content_chunk = {
            # 合并响应公共字段。
            **chunk_base,
            # choices 中返回完整文本增量。
            "choices": [{"index": 0, "delta": {"content": message.get("content", "")}, "finish_reason": None}],
        # 结束文本数据块。
        }
        # 将文本数据块编码为 SSE 事件并发送。
        yield f"data: {json.dumps(content_chunk, ensure_ascii=False)}\n\n"

    # 创建只包含 finish_reason 的结束数据块。
    finish_chunk = {
        # 合并响应公共字段。
        **chunk_base,
        # delta 为空，并通过 finish_reason 告知客户端本轮结束原因。
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    # 结束本轮完成数据块。
    }
    # 发送本轮完成数据块。
    yield f"data: {json.dumps(finish_chunk, ensure_ascii=False)}\n\n"
    # 发送 OpenAI SSE 协议规定的最终结束标记。
    yield "data: [DONE]\n\n"


# 注册 Mastra/AI SDK 使用的 OpenAI 兼容聊天接口。
@app.post("/v1/chat/completions")
def openai_chat_completions(req: OpenAIChatRequest) -> Any:
    # 至少需要一条消息才能执行聊天推理。
    if not req.messages:
        # 使用 HTTP 400 明确告知客户端请求参数无效。
        raise HTTPException(status_code=400, detail="messages 不能为空")

    # 同步执行一次完整 QLoRA 推理并生成 OpenAI 格式结果。
    completion = generate_openai_completion(req)

    # Mastra 请求流式输出时，以 SSE 格式返回相同结果。
    if req.stream:
        # 返回 text/event-stream 响应，供 AI SDK 持续读取数据块。
        return StreamingResponse(
            # 把完整结果转换成 SSE 事件迭代器。
            stream_openai_completion(completion),
            # 指定 OpenAI 流式响应使用的媒体类型。
            media_type="text/event-stream",
        # 结束 StreamingResponse 构造。
        )

    # 非流式请求直接返回标准 OpenAI Chat Completions JSON。
    return completion
