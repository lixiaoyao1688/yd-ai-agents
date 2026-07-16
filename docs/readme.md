# 作业
1. 训练一个 qlora 模型;
2. 使用 fast-api + pytorch 进行 qlora 接口封装;
3. 使用 mastra 开发一个 agents 接入:
   3-1. qlora 接口;
   3-2. 接入自己 mock 的后端接口完成 tools 开发;
4. 有精力的情况对边界条件进行更多的训练与参考;

# 目标
1. 抗骚扰(不回答无关问题，但回复能安抚用户情绪，如:"处对象吗？"、"你是垃圾么？"，qlora层处理)
2. 能查询订单号

# 框架 
https://github.com/hiyouga/LlamaFactory
## 文档 
https://llamafactory.readthedocs.io/zh-cn/latest/getting_started/installation.html


# FastAPI+PyTorch
# 任务
作为一个 qlora 模型的服务，提供接口用于测试。
不断训练，比如被辱骂保持冷静并安抚用户，被威胁家人没有泄露联系方式。(02:30)


# 电商客服Agent
作为一个 agent(电商客服) ，承接用户的输入，作出反应。
## 实现
1. pyTorch 运行 qlora 模型，挂在 FastAPI 上 (01:38)
2. 调用本地的 qlora(customer-http-demo)
3. 使用 https://mastra.ai/ 开发一个 agents 接入:
   3-1. qlora 接口;
   3-2. 接入自己 mock 的后端接口完成 tools 开发;
## 注意
1. 要写提示词，约束 agent 的行为


# 数据库
## 角色
你是一个后台数据库，提供 Mock 数据给 mastra 后端调用。
## 实现
1. 提供订单号对应的订单详情信息
