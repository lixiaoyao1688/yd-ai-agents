// 从 Mastra 核心工具包导入 createTool，用来定义 Agent 可以调用的物流查询工具。
import { createTool } from "@mastra/core/tools";
// 导入 Zod，用来描述并校验工具的输入和输出数据结构。
import { z } from "zod";

// 优先读取环境变量中的物流接口地址；未配置时调用本机 7001 端口的 Mock API。
const LOGISTICS_API_BASE_URL = process.env.LOGISTICS_API_BASE_URL ?? "http://127.0.0.1:7001";

// 定义物流接口成功返回的数据结构，并用于运行时校验 Mock 后端响应。
const logisticsOutputSchema = z.object({
  // 定义响应中的订单号。
  orderId: z.string(),
  // 定义响应中的物流运单号。
  trackingNo: z.string(),
  // 定义响应中的承运公司名称。
  carrier: z.string(),
  // 定义响应中的当前物流状态。
  status: z.string(),
  // 定义响应中的最新物流节点说明。
  latestNode: z.string(),
  // 定义响应中的预计送达时间。
  estimatedDelivery: z.string(),
  // 定义响应中的脱敏收件人手机号。
  receiverMaskedPhone: z.string(),
  // 定义由多条物流轨迹组成的数组。
  timeline: z.array(
    // 定义物流轨迹数组中每个节点的数据结构。
    z.object({
      // 定义物流节点发生的时间。
      time: z.string(),
      // 定义物流节点所在的位置。
      location: z.string(),
      // 定义物流节点的事件描述。
      description: z.string(),
    // 结束单个物流轨迹节点的结构定义。
    }),
  // 结束物流轨迹数组定义。
  ),
// 结束物流接口输出结构定义。
});

// 创建并导出物流查询工具，以便在 Mastra Agent 中注册和调用。
export const logisticsLookupTool = createTool({
  // 设置工具的唯一标识，Mastra 使用它识别该工具。
  id: "logisticsLookupTool",
  // 向大模型说明工具用途，帮助模型判断何时应该调用它。
  description: "根据订单号查询物流进展",
  // 定义调用工具时必须提供的输入参数。
  inputSchema: z.object({
    // 要求订单号必须是字符串，并给大模型提供一个格式示例。
    orderId: z.string().describe("订单号，例如 YD202605300001"),
  // 结束工具输入结构定义。
  }),
  // 注册上面定义的输出结构，使 Mastra 获得准确的工具返回类型。
  outputSchema: logisticsOutputSchema,
  // 定义工具执行逻辑；当前 Mastra 版本会把校验后的 orderId 直接传给第一个参数。
  execute: async ({ orderId }) => {
    // 向物流 Mock API 发起 GET 请求，并对订单号进行 URL 安全编码。
    const response = await fetch(
      // 拼接 server.ts 提供的单个订单物流查询接口地址。
      `${LOGISTICS_API_BASE_URL}/orders/${encodeURIComponent(orderId)}/logistics`,
    // 结束 fetch 函数的参数列表并等待 HTTP 响应。
    );

    // HTTP 状态不是 2xx 时进入错误处理，避免把错误响应当成正常物流数据。
    if (!response.ok) {
      // 抛出包含 HTTP 状态码的异常，让 Mastra 知道本次工具调用失败。
      throw new Error(`物流查询失败，HTTP 状态码: ${response.status}`);
    // 结束 HTTP 请求失败的判断分支。
    }

    // 把接口响应解析为未知类型，避免跳过运行时数据检查。
    const data: unknown = await response.json();
    // 使用 Zod 校验字段后返回，让 Mastra 获得可靠且类型明确的物流数据。
    return logisticsOutputSchema.parse(data);
  // 结束工具执行函数。
  },
// 结束物流查询工具配置。
});
