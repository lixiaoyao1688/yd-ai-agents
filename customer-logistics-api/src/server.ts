// 导入 Fastify 的 CORS 插件，允许其他端口上的前端或 Agent 调用本服务。
import cors from "@fastify/cors";
// 导入 Fastify Web 框架，用来创建 HTTP 服务器和注册接口路由。
import Fastify from "fastify";
// 导入 Zod，用来校验客户端传入的订单号参数。
import { z } from "zod";

// 定义单条物流信息在 TypeScript 中必须具有的数据结构。
type LogisticsStatus = {
  // 保存业务系统中的订单号。
  orderId: string;
  // 保存物流公司的运单号。
  trackingNo: string;
  // 保存承运物流公司的名称。
  carrier: string;
  // 限定物流状态只能是以下五个字符串之一。
  status: "created" | "shipped" | "in_transit" | "delivering" | "delivered";
  // 保存包裹当前最新的物流节点说明。
  latestNode: string;
  // 保存预计送达时间。
  estimatedDelivery: string;
  // 保存经过脱敏处理的收件人手机号。
  receiverMaskedPhone: string;
  // 保存物流轨迹数组，数组中的每一项代表一个物流节点。
  timeline: Array<{
    // 保存该物流节点发生的时间。
    time: string;
    // 保存该物流节点所在的位置。
    location: string;
    // 保存该物流节点的事件描述。
    description: string;
  // 结束单个物流轨迹节点的类型定义。
  }>;
// 结束物流信息类型的定义。
};

// 使用内存对象充当 Mock 数据库，键是订单号，值是完整物流信息。
const statuses: Record<string, LogisticsStatus> = {
  // 定义订单 YD202605300001 对应的 Mock 物流记录。
  "YD202605300001": {
    // 设置订单号。
    orderId: "YD202605300001",
    // 设置物流运单号；示例中暂时与订单号相同。
    trackingNo: "YD202605300001",
    // 设置承运公司。
    carrier: "顺丰速运",
    // 设置当前状态为运输途中。
    status: "in_transit",
    // 设置当前最新物流节点的文字说明。
    latestNode: "包裹已到达上海分拨中心，等待下一站转运。",
    // 设置预计送达时间，并使年份与示例订单号保持一致。
    estimatedDelivery: "2026-06-01 18:00 前",
    // 设置脱敏后的收件人手机号。
    receiverMaskedPhone: "138****9897",
    // 开始定义该订单的物流轨迹。
    timeline: [
      // 第一条轨迹表示商品从杭州仓出库。
      { time: "2026-05-30 09:12", location: "杭州仓", description: "商品已出库" },
      // 第二条轨迹表示快件在杭州转运中心被揽收。
      { time: "2026-05-30 15:48", location: "杭州转运中心", description: "快件已揽收" },
      // 第三条轨迹表示快件到达上海分拨中心。
      { time: "2026-05-31 08:20", location: "上海分拨中心", description: "到达分拨中心" },
    // 结束物流轨迹数组。
    ],
  // 结束该订单的物流记录。
  },
  // 定义一个刚创建、等待仓库处理的订单，方便测试 created 状态。
  "YD202607160002": {
    // 设置订单号。
    orderId: "YD202607160002",
    // 设置物流运单号。
    trackingNo: "YT202607160002",
    // 设置承运公司。
    carrier: "圆通速递",
    // 设置当前状态为物流单已创建。
    status: "created",
    // 设置当前最新物流节点的文字说明。
    latestNode: "物流单已创建，等待仓库出库。",
    // 设置预计送达时间。
    estimatedDelivery: "2026-07-19 20:00 前",
    // 设置脱敏后的收件人手机号。
    receiverMaskedPhone: "139****1024",
    // 开始定义该订单的物流轨迹。
    timeline: [
      // 第一条轨迹表示商家已经创建物流单。
      { time: "2026-07-16 10:05", location: "苏州仓", description: "物流单已创建" },
    // 结束物流轨迹数组。
    ],
  // 结束该订单的物流记录。
  },
  // 定义一个已经发货、等待转运的订单，方便测试 shipped 状态。
  "YD202607150003": {
    // 设置订单号。
    orderId: "YD202607150003",
    // 设置物流运单号。
    trackingNo: "ZTO202607150003",
    // 设置承运公司。
    carrier: "中通快递",
    // 设置当前状态为已经发货。
    status: "shipped",
    // 设置当前最新物流节点的文字说明。
    latestNode: "快件已由深圳仓发出，等待进入转运中心。",
    // 设置预计送达时间。
    estimatedDelivery: "2026-07-18 18:00 前",
    // 设置脱敏后的收件人手机号。
    receiverMaskedPhone: "136****5678",
    // 开始定义该订单的物流轨迹。
    timeline: [
      // 第一条轨迹表示商品已经完成打包。
      { time: "2026-07-15 13:20", location: "深圳仓", description: "商品已打包" },
      // 第二条轨迹表示快递员已经揽收快件。
      { time: "2026-07-15 17:45", location: "深圳仓", description: "快件已揽收并发出" },
    // 结束物流轨迹数组。
    ],
  // 结束该订单的物流记录。
  },
  // 定义一个正在派送的订单，方便测试 delivering 状态。
  "YD202607140004": {
    // 设置订单号。
    orderId: "YD202607140004",
    // 设置物流运单号。
    trackingNo: "JD202607140004",
    // 设置承运公司。
    carrier: "京东物流",
    // 设置当前状态为派送中。
    status: "delivering",
    // 设置当前最新物流节点的文字说明。
    latestNode: "快递员正在派送，请保持电话畅通。",
    // 设置预计送达时间。
    estimatedDelivery: "2026-07-16 18:00 前",
    // 设置脱敏后的收件人手机号。
    receiverMaskedPhone: "158****2468",
    // 开始定义该订单的物流轨迹。
    timeline: [
      // 第一条轨迹表示商品从北京仓出库。
      { time: "2026-07-14 08:30", location: "北京仓", description: "商品已出库" },
      // 第二条轨迹表示包裹到达朝阳营业部。
      { time: "2026-07-16 06:50", location: "北京朝阳营业部", description: "包裹已到达配送站" },
      // 第三条轨迹表示快递员开始派送。
      { time: "2026-07-16 09:10", location: "北京市朝阳区", description: "快递员正在派送" },
    // 结束物流轨迹数组。
    ],
  // 结束该订单的物流记录。
  },
  // 定义一个已经签收的订单，方便测试 delivered 状态。
  "YD202607100005": {
    // 设置订单号。
    orderId: "YD202607100005",
    // 设置物流运单号。
    trackingNo: "STO202607100005",
    // 设置承运公司。
    carrier: "申通快递",
    // 设置当前状态为已经签收。
    status: "delivered",
    // 设置当前最新物流节点的文字说明。
    latestNode: "包裹已由本人签收，感谢您使用申通快递。",
    // 已签收订单保留实际完成送达的时间。
    estimatedDelivery: "2026-07-12 14:26 已送达",
    // 设置脱敏后的收件人手机号。
    receiverMaskedPhone: "187****3306",
    // 开始定义该订单的物流轨迹。
    timeline: [
      // 第一条轨迹表示商品从广州仓出库。
      { time: "2026-07-10 11:15", location: "广州仓", description: "商品已出库" },
      // 第二条轨迹表示快件到达目的地网点。
      { time: "2026-07-12 07:40", location: "广州天河网点", description: "快件已到达目的地网点" },
      // 第三条轨迹表示快件已经由本人签收。
      { time: "2026-07-12 14:26", location: "广州市天河区", description: "本人已签收" },
    // 结束物流轨迹数组。
    ],
  // 结束该订单的物流记录。
  },
// 结束 Mock 物流数据库对象。
};

// 定义订单查询参数的校验规则：orderId 必须是长度至少为 1 的字符串。
const querySchema = z.object({
  // 校验路径参数中的 orderId，防止收到空字符串或非字符串数据。
  orderId: z.string().min(1),
// 结束查询参数校验对象。
});

// 创建 Fastify 应用，并开启请求日志输出。
const app = Fastify({ logger: true });
// 注册 CORS 插件；origin: true 会允许并回显发起请求的来源。
await app.register(cors, { origin: true });

// 注册健康检查接口，调用 GET /health 可以判断服务是否正常运行。
app.get("/health", async () => ({
  // 表示服务当前运行正常。
  ok: true,
  // 返回当前服务的名称，方便调用方识别服务。
  service: "logistics-mock-api",
// 结束健康检查响应对象和路由注册。
}));

// 注册单个订单物流查询接口，orderId 从 URL 路径参数中取得。
app.get("/orders/:orderId/logistics", async (request, reply) => {
  // 使用 Zod 安全解析并校验 request.params，不通过时不会抛出异常。
  const parsed = querySchema.safeParse(request.params);
  // 如果参数未通过校验，则向客户端返回 HTTP 400。
  if (!parsed.success) {
    // 返回统一的订单号无效错误码，并立即结束当前请求。
    return reply.status(400).send({ error: "INVALID_ORDER_ID" });
  // 结束参数校验失败分支。
  }

  // 使用校验后的订单号从 Mock 数据库中读取物流信息。
  const result = statuses[parsed.data.orderId];
  // 如果订单号在 Mock 数据库中不存在，则返回 HTTP 404。
  if (!result) {
    // 返回订单不存在的错误码和便于用户理解的中文说明。
    return reply.status(404).send({
      // 提供方便程序判断的错误码。
      error: "ORDER_NOT_FOUND",
      // 提供可以展示给调用者的错误消息。
      message: "未查询到该订单的物流信息",
    // 结束 404 响应对象并发送响应。
    });
  // 结束订单不存在的判断分支。
  }

  // 查询成功时直接返回完整的物流信息对象，Fastify 会自动序列化为 JSON。
  return result;
// 结束单个订单物流查询路由。
});

// 注册订单列表接口，调用 GET /orders 可以查看所有 Mock 订单的摘要。
app.get("/orders", async () => ({
  // 把 Mock 数据库中的每条完整记录转换为只包含三个字段的摘要。
  items: Object.values(statuses).map((item) => ({
    // 返回订单号。
    orderId: item.orderId,
    // 返回物流运单号。
    trackingNo: item.trackingNo,
    // 返回当前物流状态。
    status: item.status,
  // 结束单条订单摘要和 map 转换函数。
  })),
// 结束订单列表响应对象和路由注册。
}));

// 从环境变量读取端口；没有配置 PORT 时使用 7001。
const port = Number(process.env.PORT ?? 7001);
// 从环境变量读取监听地址；默认监听全部网卡，便于本机其他服务或容器访问。
const host = process.env.HOST ?? "0.0.0.0";

// 启动 Fastify HTTP 服务器，并等待端口开始监听。
await app.listen({ port, host });
