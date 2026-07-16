// 导入 Mastra 主类，用来注册和运行 Agent。
import { Mastra } from "@mastra/core/mastra";
// 导入已经定义好的客服 Agent。
import { customerServiceAgent } from "./agents/customer-service-agent.js";

// 创建并导出 Mastra 应用实例。
export const mastra = new Mastra({
  // 注册项目中可以使用的 Agent。
  agents: {
    // 注册客服 Agent，之后会显示在 Mastra Studio 中。
    customerServiceAgent,
  },
});