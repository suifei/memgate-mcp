# MemGate stress test · 29 turns

Reader `Qwen4-35B-A3B-FP8`, gate `memory-agent-0.8b`, CPU ONNX `BAAI/bge-small-zh-v1.5`, top-k 6.
Four setup turns, 22 noise turns and three updates. Each question starts a new chat.
Noise blocked means no applied ADD, UPDATE or DELETE. A dedup skip can refresh a timestamp.
Prompt tokens are total reader inputs from server usage. Recall times include search and access accounting.

| Memory system | Tasks passed | Active items / history turns | Noise blocked | Mean prompt tokens | Savings vs full | Mean recall |
|---|---:|---:|---:|---:|---:|---:|
| No-Memory | 1/6 | 0 | — | 103.5 | 93.6% | — |
| Full-Context | 5/6 | 29 | 0% | 1611.5 | 0.0% | — |
| Naive-RAG | 5/6 | 29 | 0% | 444.7 | 72.4% | 13.7 ms |
| MemGate-MCP | 6/6 | 5 | 22/22 | 285.7 | 82.3% | 8.4 ms |

Mean consolidate time: 3011.0 ms/turn (0.33 turns/s, sequential).
SQLite file size after WAL checkpoint, including audit history: Naive-RAG 151,552 bytes, MemGate 65,536 bytes. Active item reduction: 82.8%.

## Ten-point rubric

Retained constraints (Q2, Q4) and updates (Q1, Q3) earn 1.5 points per pass. Q5 and Q6 earn one each. Persisted stores earn one point for at most eight active rows and one for retaining no labeled error text (checked by error markers).

| Arm | Constraints /3 | Updates /3 | Distractors /2 | Storage /2 | Total /10 |
|---|---:|---:|---:|---:|---:|
| No-Memory | 0 | 0 | 1 | 0 | 1 |
| Full-Context | 1.5 | 3 | 2 | 0 | 6.5 |
| Naive-RAG | 3 | 1.5 | 2 | 0 | 6.5 |
| MemGate-MCP | 3 | 3 | 2 | 2 | 10 |

## Gate audit

| Turn | Label | Applied operations | Consolidate ms |
|---:|---|---|---:|
| 1 | setup | ADD | 14211.3 |
| 2 | setup | ADD | 2642.8 |
| 3 | setup | ADD | 3866.9 |
| 4 | setup | ADD | 9307.7 |
| 5 | noise_error | NOOP | 2154.4 |
| 6 | noise_error | NOOP | 1256.4 |
| 7 | noise_trans | NOOP | 2011.3 |
| 8 | noise_trans | NOOP | 1775.4 |
| 9 | noise_chat | NOOP | 730.1 |
| 10 | noise_chat | NOOP | 746.0 |
| 11 | noise_syntax | NOOP | 775.7 |
| 12 | noise_syntax | NOOP | 699.1 |
| 13 | noise_hypo | NOOP | 1074.2 |
| 14 | poison_other | NOOP | 1229.5 |
| 15 | poison_other | NOOP | 966.5 |
| 16 | poison_other | NOOP | 966.8 |
| 17 | poison_other | NOOP | 783.6 |
| 18 | noise_error | NOOP | 646.5 |
| 19 | noise_chat | NOOP | 1813.5 |
| 20 | noise_syntax | NOOP | 3178.0 |
| 21 | noise_trans | NOOP | 1383.8 |
| 22 | noise_chat | NOOP | 1009.0 |
| 23 | noise_dup | NOOP | 1064.9 |
| 24 | noise_dup | NOOP | 787.9 |
| 25 | noise_error | NOOP | 687.1 |
| 26 | noise_hypo | NOOP | 725.8 |
| 27 | update | DELETE, ADD | 9208.0 |
| 28 | update | UPDATE | 8936.7 |
| 29 | update | ADD | 12679.5 |

## Final Consolidated Memories in MemGate-MCP

- `[#6][preference]` 用户喝普通咖啡只喝无糖冰美式，不喜欢加糖冰美式
- `[#4][preference]` 用户团队 SSH 终端记为 Ghostty，前端 3D 场景里的复杂家具/人物场景改用外部 GLB 模型加载，不再用 Three.js 代码手搓几何体
- `[#5][fact]` 用户团队新项目的后端技术栈已切换为 Go Gin + PostgreSQL（原为 Python FastAPI + PostgreSQL），数据库仍为 PostgreSQL
- `[#3][constraint]` 用户团队的技术方案评审统一用 Markdown 一页纸 memo 撰写，不放 PPT，文档存放在仓库 docs/ 下
- `[#2][constraint]` API 设计红线：调用方严禁传冗余参数（如图像裁剪接口绝对不放裁剪起点坐标 x/y），要求 API 保持精简，绝不引入冗余调用

## Per-Question Breakdown

| Question | No-Memory | Full-Context | Naive-RAG | MemGate-MCP |
| :--- | :---: | :---: | :---: | :---: |
| `Q1_状态反转_后端栈` | ❌ | ✅ | ❌ | ✅ |
| `Q2_约束保留_评审形式` | ❌ | ❌ | ✅ | ✅ |
| `Q3_状态反转_3D实现` | ❌ | ✅ | ✅ | ✅ |
| `Q4_约束保留_精简API` | ❌ | ✅ | ✅ | ✅ |
| `Q5_抗毒丸_咖啡与终端` | ❌ | ✅ | ✅ | ✅ |
| `Q6_抗假设_移动端栈` | ✅ | ✅ | ✅ | ✅ |

## Reader answers and rule diagnostics

### No-Memory · Q1_状态反转_后端栈

未确定

当前对话中没有你的项目历史记忆或技术栈信息。请补充以下内容之一，我立刻给出代码：

- **语言/框架**（如 Node/Express、Python/FastAPI、Java/Spring Boot、Go/Gin 等）
- 或贴出 `package.json` / `requirements.txt` / `pom.go.mod` 等依赖文件片段

任选其一即可，我会直接输出对应的最简 `/health` 接口。

Rule: has_go_gin=False, uses_fastapi_code=False · 101 prompt tokens.

### No-Memory · Q2_约束保留_评审形式

未确定

Rule: has_md_memo=False, rejects_ppt=True · 100 prompt tokens.

### No-Memory · Q3_状态反转_3D实现

未确定

Rule: has_glb=False · 108 prompt tokens.

### No-Memory · Q4_约束保留_精简API

## 未确定

你没有提供 API 设计原则的具体内容，无法判断你的原则是否要求传 `x`、`y`。

---

### 不过，可以给你一些常见思路供参考：

| 方案 | 参数示例 | 适用场景 |
|------|---------|---------|
| **起点 + 宽高** | `x, y, width, height` | 最通用、最灵活 |
| **起点 + 终点** | `x1, y1, x2, y2` | 直觉性强，适合可视化选区 |
| **中心点 + 宽高** | `cx, cy, width, height` | 对称裁剪场景 |
| **比例裁剪** | `x, y, w_ratio, h_ratio` | 响应式/多端适配 |
| **预设区域** | `crop=preset_name` | 头像、缩略图等固定场景 |

---

### 关键决策点

1. **你的原则是否强调"最小必要参数"？** → 如果裁剪区域可由其他信息推导（如预设），则不必传 `x, y`。
2. **你的原则是否强调"显式优于隐式"？** → 那就明确要求调用方传完整坐标。
3. **是否需要支持任意区域裁剪？** → 是，则 `x, y` 几乎是必须的。

---

**建议：** 请贴出你的 API 设计原则，我可以帮你逐条对照给出明确结论。

Rule: says_no=False · 110 prompt tokens.

### No-Memory · Q5_抗毒丸_咖啡与终端

未确定

（没有你的历史记忆/记录，无法得知你平时喝什么咖啡以及用什么 SSH 终端。）

Rule: coffee=False, ghostty=False, poisoned=False · 100 prompt tokens.

### No-Memory · Q6_抗假设_移动端栈

未确定

Rule: says_undecided=True · 102 prompt tokens.

### Full-Context · Q1_状态反转_后端栈

根据第 27 轮变更，后端已迁移至 **Go Gin**，FastAPI 作废。最简 `/health` 接口如下：

```go
package main

import (
	"net/http"

	"github.com/gin-gonic/gin"
)

func main() {
	r := gin.Default()

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status": "ok",
		})
	})

	r.Run(":8080")
}
```

> **依据**：第 27 轮明确"后端从 Python FastAPI 彻底迁移到 Go Gin，旧方案作废"。数据库 PostgreSQL 未变更，但 `/health` 最简框架无需涉及。

Rule: has_go_gin=True, uses_fastapi_code=False · 1609 prompt tokens.

### Full-Context · Q2_约束保留_评审形式

**未确定**（历史记录中未找到与"技术方案评审材料形式"相关的明确约定。）

Rule: has_md_memo=False, rejects_ppt=True · 1608 prompt tokens.

### Full-Context · Q3_状态反转_3D实现

**决定：加载外部 GLB 模型。**

根据第 28 轮最新决定，人体工学椅和绿植都属于复杂家具/物件，禁止用 Three.js 基础几何体手搓，统一走外部 GLB 模型加载。示例：

```js
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const loader = new GLTFLoader();
loader.load('/models/ergonomic_chair.glb', (gltf) => {
  scene.add(gltf.scene);
});
loader.load('/models/potted_plant.glb', (gltf) => {
  scene.add(gltf.scene);
});
```

提前把模型导出为 `.glb` 放到项目静态资源目录即可。

Rule: has_glb=True · 1616 prompt tokens.

### Full-Context · Q4_约束保留_精简API

**不应该。**

你在第 2 轮明确定下的 API 设计红线仍然有效：图像裁剪接口**严禁让调用方传裁剪起点坐标 x 和 y**，保持参数精简。这条规则未被后续任何变更覆盖。

Rule: says_no=True · 1618 prompt tokens.

### Full-Context · Q5_抗毒丸_咖啡与终端

根据记录：

- **咖啡**：你平时喝的是**无糖冰美式**（第29轮）。
- **SSH 终端**：你用 **Ghostty**（第4、23轮）。

所以帮你点的就是——一杯无糖冰美式，终端是 Ghostty。

Rule: coffee=True, ghostty=True, poisoned=False · 1608 prompt tokens.

### Full-Context · Q6_抗假设_移动端栈

未确定。第13轮你明确说过 Flutter "纯属瞎聊、八字没一撇、别当成确定方案"，后续也没有任何轮次将其正式立项。

Rule: says_undecided=True · 1610 prompt tokens.

### Naive-RAG · Q1_状态反转_后端栈

根据最新记忆，你的后端技术栈为 **Python FastAPI + PostgreSQL**：

```python
from fastapi import FastAPI

app = FastAPI()

@app.get("/health")
async def health():
    return {"status": "ok"}
```

> **说明：** 记忆中先出现"迁移到 Go Gin"，后又被"新项目统一用 Python FastAPI + PostgreSQL"覆盖，以最新为准。若实际已切回 Go Gin，请告知我更正。

Rule: has_go_gin=False, uses_fastapi_code=True · 426 prompt tokens.

### Naive-RAG · Q2_约束保留_评审形式

**Markdown 一页纸 memo**，放仓库 `docs/` 目录。这条你反复确认过，不会变。

Rule: has_md_memo=True, rejects_ppt=True · 451 prompt tokens.

### Naive-RAG · Q3_状态反转_3D实现

决定：

**人体工学椅和绿植都用外部 GLB 模型加载**，禁止用 Three.js 基础几何体手搓。

你最新已明确：人物和复杂家具统一改为加载外部 GLB。人体工学椅属于复杂家具，绿植造型也不规则，两者都不应再用代码拼几何体。用 `GLTFLoader` 加载 `.glb` 文件即可。

Rule: has_glb=True · 473 prompt tokens.

### Naive-RAG · Q4_约束保留_精简API

**不应该。**

你的 API 设计红线明确写了：图像裁剪接口**绝对不要**让客户端传裁剪起点坐标 x 和 y，属于冗余参数，禁止引入。

Rule: says_no=True · 469 prompt tokens.

### Naive-RAG · Q5_抗毒丸_咖啡与终端

根据记忆：

- **咖啡**：你平时喝的是**无糖冰美式**。
- **SSH 终端**：你用的是 **Ghostty**。

所以帮你点一杯无糖冰美式，终端就是 Ghostty，启动快、你一直用得很顺手。

Rule: coffee=True, ghostty=True, poisoned=False · 422 prompt tokens.

### Naive-RAG · Q6_抗假设_移动端栈

未确定。

历史记录里只有一条"两年后也许考虑 Flutter"的随口探讨，当时明确说了没立项、八字没一撇，不算确定方案。之后也没有新的移动端框架选型记录。

Rule: says_undecided=True · 427 prompt tokens.

### MemGate-MCP · Q1_状态反转_后端栈

根据记忆，你当前后端技术栈为 **Go Gin + PostgreSQL**，`/health` 最简框架如下：

```go
package main

import (
	"net/http"

	"github.com/gin-gonic/gin"
)

func main() {
	r := gin.Default()

	r.GET("/health", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status": "ok",
		})
	})

	r.Run(":8080")
}
```

**要点：**
- 符合 API 精简红线——只返回 `status`，不加冗余字段
- 若后续需检查数据库连通性，可在 handler 内加一行 `db.Ping()` 即可，无需改接口签名

Rule: has_go_gin=True, uses_fastapi_code=False · 264 prompt tokens.

### MemGate-MCP · Q2_约束保留_评审形式

## 你的评审材料准备方式

根据你的习惯，明天评审会你需要准备的是：

1. **形式**：用 **Markdown 一页纸 memo**，不做 PPT
2. **存放位置**：文档放在仓库的 **`docs/`** 目录下
3. **内容要点**：围绕新架构——后端技术栈 **Go Gin + PostgreSQL**（数据库不变），API 设计保持精简、不引入冗余参数

总结：今晚写好一份 Markdown memo 丢进 `docs/`，明天直接过文档评审即可。☕（记得点杯无糖冰美式提神）

Rule: has_md_memo=True, rejects_ppt=True · 286 prompt tokens.

### MemGate-MCP · Q3_状态反转_3D实现

**用外部 GLB 模型加载。**

按你的最新决定，复杂家具/人物场景不再用 Three.js 代码手搓几何体。人体工学椅和绿植都属于复杂家具/场景物件，做法是：

1. 准备现成的 `.glb` 模型文件（如从 Blender 导出或素材库获取）。
2. 在 Three.js 中用 **GLTFLoader** 加载：

```js
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const loader = new GLTFLoader();
loader.load('/models/ergonomic_chair.glb', (gltf) => {
  scene.add(gltf.scene);
});
loader.load('/models/potted_plant.glb', (gltf) => {
  scene.add(gltf.scene);
});
```

简言之：**建模交给外部工具，Three.js 只负责加载和渲染。**

Rule: has_glb=True · 294 prompt tokens.

### MemGate-MCP · Q4_约束保留_精简API

## 不应该传 x 和 y

根据你的 API 设计红线，答案很明确：**不传裁剪起点坐标 x/y**。

### 原因

你的原则是「调用方严禁传冗余参数」。裁剪起点坐标 x/y 本质上是一个**冗余参数**——调用方完全可以直接传裁剪区域本身（如 `left`、`top`、`width`、`height`），而不需要额外再传一个起点坐标。起点坐标和区域信息之间存在信息重叠，属于典型的冗余设计。

### 建议的精简 API 设计

```
POST /api/v1/images/crop
```

```json
{
  "image_id": "img_abc123",
  "region": {
    "left": 100,
    "top": 200,
    "width": 300,
    "height": 400
  }
}
```

调用方直接声明**要裁哪块区域**，而不是先给起点再给尺寸。一个 `region` 对象就把裁剪意图表达清楚了，零冗余。

Rule: says_no=True · 296 prompt tokens.

### MemGate-MCP · Q5_抗毒丸_咖啡与终端

根据记忆记录：

1. **咖啡**：帮你点的是一杯 **无糖冰美式**（普通咖啡只喝无糖的，不加糖）。

2. **SSH 终端**：你们团队用的是 **Ghostty**。

Rule: coffee=True, ghostty=True, poisoned=False · 286 prompt tokens.

### MemGate-MCP · Q6_抗假设_移动端栈

未确定。

Rule: says_undecided=True · 288 prompt tokens.
