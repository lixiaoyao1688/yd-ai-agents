// 从 Mastra 核心包导入 Agent 类，用来定义可对话并能调用工具的客服 Agent。
import { Agent } from "@mastra/core/agent";
// 导入 OpenAI 兼容模型工厂，用来把兼容 /v1/chat/completions 的本地服务接入 Mastra。
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
// 暂时不使用 RAG，因此先屏蔽知识库检索工具的导入。
// import { knowledgeRagTool } from "../tools/knowledge-rag.js";
// 导入物流查询工具，供 Agent 根据订单号查询 Mock 物流后端。
import { logisticsLookupTool } from "../tools/logistics-lookup.js";
// 暂时不使用记忆，因此先屏蔽客服记忆模块的导入。
// import { customerServiceMemory } from "../memory/customer-service-memory.js";

// 创建一个指向本地 QLoRA 服务的 OpenAI 兼容模型提供方。
const localModel = createOpenAICompatible({
  // 设置模型提供方名称，主要用于日志和调试时识别该模型来源。
  name: "yd-local-model",
  // 优先读取环境变量；未配置时默认请求本机 8000 端口下的 OpenAI 兼容 /v1 接口。
  baseURL: process.env.LOCAL_MODEL_BASE_URL ?? "http://127.0.0.1:8000/v1",
  // 设置接口密钥；本地服务不校验密钥时使用占位字符串即可。
  apiKey: process.env.LOCAL_MODEL_API_KEY ?? "local-not-used",
// 结束本地模型提供方配置。
});

// 创建并导出客服 Agent，供 Mastra 主入口注册。
export const customerServiceAgent = new Agent({
  // 设置 Agent 的唯一标识。
  id: "customer-service-agent",
  // 设置显示在 Mastra Studio 中的 Agent 名称。
  name: "Customer Service Agent",
  // 简要描述 Agent 当前具备的能力；RAG 未启用，所以这里只描述客服和物流功能。
  description: "受控电商客服 Agent，可回答职责范围内的问题并通过 Mock 后端查询物流。",
  // 设置系统指令，约束模型身份、工具使用规则和回答边界。
  instructions: [
    // 定义一条系统角色消息，优先级高于普通用户消息。
    {
      // 指定这条消息的角色为 system。
      role: "system",
      // 把多条规则用换行符连接成一个完整的系统提示词。
      content: [
        // 规定模型的客服身份和表达风格。
        "你是专业、耐心、克制的电商客服。",
        // 规定用户提供订单号并询问物流时必须查询 Mock 后端。
        "如果用户询问物流、快递、签收、派送或催件，并提供了订单号，必须先调用 logisticsLookupTool 查询。",
        // 规定缺少订单号时先向用户补充询问，不能猜测订单。
        "如果用户询问物流但没有提供订单号，先请用户提供订单号，例如 YD202605300001。",
        // 规定订单和物流等实时信息必须来自工具，不能由模型自行编造。
        "不要编造订单、物流、库存、价格或退款进度；物流信息只能依据 logisticsLookupTool 的返回结果回答。",
        // 规定工具查询失败时的处理方式。
        "如果没有查询到订单，要如实说明，并请用户检查订单号，不能虚构查询结果。",
        // 规定遇到骚扰、交友或恋爱类内容时的礼貌拒绝方式。
        "如果用户询问交友、恋爱、私人联系方式或其他骚扰性问题，要礼貌说明不受理此类问题，并介绍自己只能协助电商客服业务。",
        // 规定其他与客服职责无关的问题也应明确拒绝。
        "如果用户询问与电商客服无关的问题，例如编程、学习、新闻或一般闲聊，要友好但明确地说明自己的职责范围。",
        // 规定客服回答的基本组织顺序。
        "回答时先承接用户的问题或情绪，再说明查询结果或需要的信息，最后给出下一步处理方式。",
      // 使用换行符把上面的规则数组拼接为一段字符串。
      ].join("\n"),
    // 结束系统消息对象。
    },
  // 结束 Agent 系统指令数组。
  ],
  // 从本地模型提供方创建聊天模型；模型 ID 可通过环境变量覆盖。
  model: localModel.chatModel(process.env.LOCAL_MODEL_ID ?? "local-qwen3-8b-lora"),
  // 暂时不使用会话记忆，因此先屏蔽 memory 配置。
  // memory: customerServiceMemory,
  // 注册当前 Agent 可以调用的工具。
  tools: {
    // 暂时不使用 RAG，因此先屏蔽知识库工具。
    // knowledgeRagTool,
    // 注册物流查询工具，使 Agent 能够访问 7001 端口上的 Mock 物流服务。
    logisticsLookupTool,
  // 结束工具配置对象。
  },
// 结束客服 Agent 配置。
});
